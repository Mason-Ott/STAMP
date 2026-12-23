"""Pen at pixel level: find the ink on a slide and say which pixels of a tile it covers.

Used by the extract step (`filters.pen_mask`) to set ink pixels to white instead
of removing the tile, so the tissue next to a stroke stays in the bag.

Ink is found on a low-resolution picture of the whole slide (a mosaic of its tile
images, about `cell_um` per pixel), not tile by tile, so a stroke is followed
across tile borders and into its pale, thin ends:

* blue / green / teal / navy ink: strict seeds (red clearly the lowest channel, dull
  navy edges, large dark navy areas), grown through looser colour tests, then
  tinted tissue and ink over tissue (blue shifted against the slide's own tissue)
  only near ink already found;
* red ink: strict seeds (red far above green and blue), grown through a looser red
  test (only the ink: tissue inside a ring is kept);
* then closed (gaps in a stroke), small holes filled, and dilated by
  `dilation_cells`, so the faint edge of a stroke is covered.

Black ink is found per tile: pixels that are dark and grey, in tiles where at least
`black_share` of the pixels are. Folded tissue is dark but purple, and a tile with
only a few dark pixels is left alone. Thin black fibres and lines are found by
`black_lines` instead.

`ink_mask` puts everything found on a tile together.
"""

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import numpy.typing as npt
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage

from stamp.preprocessing.slides.image_ops import (
    blur,
    darkest_brightest,
    dilate,
    parts,
)
from stamp.preprocessing.slides.tile_cache import TilePosition, tile_members
from stamp.preprocessing.slides.tile_quality import blue_teal_ink


class PenMaskRule(BaseModel):
    """Which pixels count as ink, see the module docstring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    colour: bool = True
    """Mask blue, green and red ink (found on the whole slide)."""

    cell_um: float = Field(default=12.0, gt=0)
    """Size of a pixel of the slide picture the colour ink is found on."""

    dilation_cells: int = Field(default=4, ge=0)
    """Ink found is widened by this many pixels of the slide picture."""

    black: bool = True
    """Mask black ink (found per tile)."""

    black_cutoff: int = Field(default=55, gt=0, lt=256)
    """A black pixel has all channels below this ..."""

    black_max_chroma: int = Field(default=30, ge=0)
    """... and at most this spread between its channels."""

    black_share: float = Field(default=0.30, gt=0, le=1)
    """Only tiles with at least this share of black pixels have them masked. The
    filter step's default is 0.12; folded tissue goes up to about a quarter."""

    black_dilation_px: int = Field(default=2, ge=0)
    """Black pixels are widened by this many tile pixels."""

    blue_teal: bool = False
    """Also mask blue and teal ink found per tile (`tile_quality.blue_teal_ink`), which the slide-level colour
    mask leaves: faint strokes, stroke ends, specks. Pair with `tile_quality.max_blue_ink` to drop the tiles
    where it covers most of the tile."""

    black_lines: bool = False
    """Also mask black fibres, hairs and thin pen lines found per tile (see `black_lines`), which `black` leaves
    because they cover far less than `black_share` of a tile."""


# Colour ink on the slide picture

_REACH = 30
"""Tint and shifted-blue tests only count this close to ink already found."""
_SHIFT_REACH = 80


def _channels(rgb: npt.NDArray[np.uint8]):
    a = rgb.astype(np.float32) + 1
    mean = a.mean(-1)
    return a[..., 0], a[..., 1], a[..., 2], mean, a.max(-1) >= 30, mean < 235


def _seeds(mask: npt.NDArray[np.bool_], min_size: int = 8) -> npt.NDArray[np.bool_]:
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    return (sizes[labels] >= min_size) & (labels > 0)


def cool_ink(rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Blue, green, teal and navy ink, before the final widening."""
    r, g, b, mean, lit, notglass = _channels(rgb)
    navy = (b > 2.0 * r) & (g >= 0.85 * r) & (mean < 85) & lit
    seed = (
        (np.minimum(g, b) > 1.6 * r) & lit
        | ((b > 1.5 * r) & (g >= r) & (mean < 140) & lit)
        | ndimage.binary_opening(navy, structure=np.ones((5, 5)))  # nuclei: too small
    )
    seed = _seeds(seed)
    weak = (
        (
            (np.minimum(g, b) > 1.08 * r)
            | ((mean < 130) & (np.minimum(g, b) >= 0.95 * r) & (b > 1.25 * r))
            | ((mean < 110) & (b > 1.3 * r))
        )
        & lit
        & notglass
    )
    core = ndimage.binary_propagation(seed, mask=weak | seed)
    near = ndimage.distance_transform_edt(~core) <= _REACH
    tint = (b > 1.15 * r) & (g >= 0.9 * r) & (mean < 225) & lit & notglass & near
    core = ndimage.binary_propagation(core, mask=core | tint)

    # ink over tissue: blue shifted against this slide's own tissue colour
    far = ndimage.distance_transform_edt(~core) > _SHIFT_REACH
    tissue = notglass & lit & (mean < 215) & far
    base = float(np.median((b / r)[tissue])) if tissue.sum() > 1000 else 1.0
    near = ndimage.distance_transform_edt(~core) <= _REACH
    shift = (b / r > 1.3 * base) & (b / r > 1.05) & notglass & lit & near
    shift = ndimage.binary_opening(shift, structure=np.ones((3, 3)))
    core = ndimage.binary_propagation(core, mask=core | shift)
    return _close_and_fill(core, fill_holes_under=400)


def red_ink(rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Red ink, before the final widening."""
    r, g, b, _, lit, notglass = _channels(rgb)
    seed = _seeds(ndimage.binary_opening((r / (g + b) > 5) & lit))
    weak = (b < 0.6 * r) & (g < 0.6 * r) & (r > 60) & notglass
    core = ndimage.binary_propagation(seed, mask=weak | seed)
    return _close_and_fill(core, fill_holes_under=400)


def _close_and_fill(
    core: npt.NDArray[np.bool_], fill_holes_under: int
) -> npt.NDArray[np.bool_]:
    """Close gaps in a stroke; fill only small holes (a ring must stay a ring)."""
    core = ndimage.binary_closing(core, iterations=4) | core
    holes = ndimage.binary_fill_holes(core) & ~core
    labels, _ = ndimage.label(holes)
    sizes = np.bincount(labels.ravel())
    return core | ((sizes[labels] < fill_holes_under) & (labels > 0))


def colour_ink_mask(
    rgb: npt.NDArray[np.uint8], dilation_cells: int
) -> npt.NDArray[np.bool_]:
    """Height x width bool array of the blue, green and red ink on a slide picture."""
    ink = cool_ink(rgb) | red_ink(rgb)
    if dilation_cells:
        ink = ndimage.binary_dilation(ink, iterations=dilation_cells)
    return ink


# The slide picture

def slide_mosaic(
    cache_file: str | Path, tile_size_um: float, cell_um: float
) -> tuple[npt.NDArray[np.uint8], tuple[float, float], int]:
    """The slide as one picture: each cached tile shrunk to `cells` x `cells` pixels
    and put where it sits on the slide, white where the slide has no tile.
    Returns (picture, (x_um, y_um) of its top-left tile, cells per tile)."""
    cells = max(2, round(tile_size_um / cell_um))
    with ZipFile(cache_file) as cache:
        members = tile_members(cache)
        if not members:
            raise ValueError(f"no tiles in {cache_file}")
        positions = np.array(list(members), dtype=np.float64)
        x0, y0 = positions.min(axis=0)
        cols = np.rint((positions[:, 0] - x0) / tile_size_um).astype(int)
        rows = np.rint((positions[:, 1] - y0) / tile_size_um).astype(int)
        picture = np.full(
            ((rows.max() + 1) * cells, (cols.max() + 1) * cells, 3), 255, np.uint8
        )
        for name, col, row in zip(members.values(), cols, rows):
            with cache.open(name) as fp:
                image = Image.open(fp)
                image.draft("RGB", (cells * 2, cells * 2))  # decode jpegs small
                small = image.convert("RGB").resize((cells, cells), Image.BOX)
            picture[
                row * cells : (row + 1) * cells, col * cells : (col + 1) * cells
            ] = np.asarray(small)
    return picture, (float(x0), float(y0)), cells


@dataclass(frozen=True)
class SlidePenMask:
    """The colour ink of one slide, to cut out of its tiles."""

    mask: npt.NDArray[np.bool_]
    origin_um: tuple[float, float]
    cells: int
    tile_size_um: float

    def for_tile(self, position: TilePosition, tile_size_px: int) -> npt.NDArray[np.bool_]:
        """Height x width bool array: the pixels of the tile at `position` with ink."""
        col = round((position[0] - self.origin_um[0]) / self.tile_size_um)
        row = round((position[1] - self.origin_um[1]) / self.tile_size_um)
        n = self.cells
        block = self.mask[row * n : (row + 1) * n, col * n : (col + 1) * n]
        if row < 0 or col < 0 or block.shape != (n, n) or not block.any():
            return np.zeros((tile_size_px, tile_size_px), bool)
        grown = Image.fromarray(block.astype(np.uint8) * 255).resize(
            (tile_size_px, tile_size_px), Image.BILINEAR
        )
        return np.asarray(grown) > 127


def slide_pen_mask(
    cache_file: str | Path, tile_size_um: float, rule: PenMaskRule
) -> SlidePenMask | None:
    """The colour ink of the slide whose tiles are in `cache_file`; None if
    `rule.colour` is off."""
    if not rule.colour:
        return None
    picture, origin, cells = slide_mosaic(cache_file, tile_size_um, rule.cell_um)
    return SlidePenMask(
        colour_ink_mask(picture, rule.dilation_cells), origin, cells, tile_size_um
    )


# Black ink, per tile

def black_ink(
    tile: npt.NDArray[np.uint8], rule: PenMaskRule
) -> npt.NDArray[np.bool_] | None:
    """The dark grey pixels of a height x width x 3 tile, widened; None if the
    tile has fewer than `rule.black_share` of them."""
    if not rule.black:
        return None
    darkest, brightest = darkest_brightest(tile)
    black = (brightest < rule.black_cutoff) & (
        brightest - darkest <= rule.black_max_chroma
    )
    if black.mean() < rule.black_share:
        return None
    if rule.black_dilation_px:
        black = dilate(black, rule.black_dilation_px)
    return black


# Black fibres and lines, per tile

_LINE_LENGTH_PX = 16


def _long(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """The connected parts of `mask` whose bounding box is at least `_LINE_LENGTH_PX` across."""
    labels, stats = parts(dilate(mask, 1))
    long = np.hypot(stats[:, 2], stats[:, 3]) >= _LINE_LENGTH_PX
    long[0] = False
    return mask & long[labels]


def black_lines(tile: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """The black fibres and lines of a height x width x 3 tile, widened by 2 px.

    Darkness does not tell a fibre from a dense nucleus, colour does: how far red and blue
    lie above green is about 5-15 on a fibre and 25 or more on equally dark nuclei. A line
    starts where that is certain and is followed into its thinner parts, where tissue
    (or glass) shines through.
    """
    rgb = blur(tile.astype(np.float32), 1)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    grey = (r + g + b) / 3
    purple = (r + b) / 2 - g
    darkest, brightest = darkest_brightest(rgb)
    chroma = brightest - darkest
    seed = (grey < 85) & (purple < 12) & (chroma < 28)
    if seed.any():
        seed = _long(seed)
    if not seed.any():
        return seed
    over_tissue = (grey < 145) & (purple < 27) & (chroma < 50)
    over_glass = (grey < 200) & (purple < 8) & (chroma < 16)
    line = _long(over_tissue | over_glass | seed)
    # everything connected to a seed, across gaps of up to 8 px
    labels, stats = parts(dilate(line, 4))
    reached = np.zeros(len(stats), bool)
    reached[labels[seed]] = True
    return dilate(line & reached[labels], 2)


def ink_mask(
    tile: npt.NDArray[np.uint8],
    rule: PenMaskRule | None,
    slide_ink: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.bool_]:
    """Every pixel of a height x width x 3 tile that `rule` masks. `slide_ink`: the slide's
    colour ink in this tile (`SlidePenMask.for_tile`), if any."""
    ink = np.zeros(tile.shape[:2], bool)
    if rule is None:
        return ink
    if slide_ink is not None:
        ink |= slide_ink
    if (black := black_ink(tile, rule)) is not None:
        ink |= black
    if rule.blue_teal:
        ink |= blue_teal_ink(tile)
    if rule.black_lines:
        ink |= black_lines(tile)
    return ink
