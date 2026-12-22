"""Steps `extract` and `extract_slides`: bag of tile positions -> bag with features.

The same code serves both: `extract_slides` runs on per-slide bags,
`extract` on (sampled) patient bags. Tile images are read from STAMP's tile
cache, written by the `tile` step. Repeated tiles (pad_mode: repeat) are only
run through the model once, and zero-padding rows get all-zero features.

What the model sees of a tile (see `prepare_tile`), in this order:
  1. the masks: the background mask, if `mask_background` (glass pixels found on
     the raw tile), and the pen mask, if `pen_mask` (ink found on the whole slide,
     plus black ink per tile). Masked pixels are set to `mask_fill` (black by
     default) in the end;
  2. stain normalisation, if any, estimated from and applied to the non-masked
     pixels only. With `stain_scope: slide` the stain is not estimated per tile
     but once per slide (`SlideMacenko`), from tissue pixels pooled over random
     tiles of that slide, with red blood cells handled as `rbc` says;
  3. pen detection of the kinds in `late_pen_kinds`, on the normalised tile
     (masked pixels counted as glass). A tile found is dropped from the bag and
     the next unflagged spare tile (rows after the sampled ones, see
     `SamplingSummary.n_spare`) takes its place;
  4. the masked pixels are set to `mask_fill` (0 by default).
"""

import dataclasses
import logging
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from stamp.preprocessing.data.bags import Bag, read_bag, write_bag
from stamp.preprocessing.extractor import Extractor
from stamp.preprocessing.slides.filters import (
    PenKind,
    PenRule,
    background_mask,
    pen_kind,
)
from stamp.preprocessing.slides.pen_mask import (
    PenMaskRule,
    SlidePenMask,
    black_ink,
    slide_pen_mask,
)
from stamp.preprocessing.slides.tile_cache import TilePosition, TileReader
from stamp.preprocessing.stain import (
    Macenko,
    RbcColour,
    SlideMacenko,
    StainFailure,
    StainMethod,
    StainNormaliser,
    collect_slide_pixels,
    load_normaliser,
)
from stamp.preprocessing.steps.models import Lazy

_logger = logging.getLogger("stamp")


@dataclass(frozen=True)
class ExtractionSettings:
    device: str
    batch_size: int
    num_workers: int
    stain_method: StainMethod = "none"
    stain_reference: Path | None = None
    """Recolour each tile to match this image before the model sees it."""
    mask_background: bool = False
    """Set the background pixels of each tile to 0 (see `background_mask`)."""
    background_cutoff: int = 220
    mask_hole_px: int = 200
    mask_outer_only: bool = False
    """Mask only background touching the tile border (see `background_mask`)."""
    stain_tissue_only: bool = False
    """Estimate the stain on tissue pixels only but set no pixel to `mask_fill`."""
    mask_fill: str = "black"
    """What masked pixels become: black (0), white (255) or tissue (mean colour of
    the non-masked pixels after stain normalisation, white if there are none)."""
    late_pen: PenRule | None = None
    late_pen_kinds: tuple[PenKind, ...] = ()
    """Pen kinds to look for on the normalised tile (needs `late_pen`)."""
    pen_mask: PenMaskRule | None = None
    """Set the ink pixels of each tile to 0 and leave them out of the stain estimate."""
    stain_scope: str = "tile"
    """tile: the stain is estimated on every tile. slide: once per slide (see
    `StainConfig.scope`)."""
    stain_slide_tiles: int = 250
    rbc: str = "include"
    """slide scope: how red blood cells are treated (see `StainConfig.rbc`)."""
    rbc_reference: Path | None = None
    """rbc "normalise": the image whose red blood cells are the target colour."""


def run(
    item: object,
    inputs: list[Path],
    output: Path,
    *,
    extractor: Lazy[Extractor],
    settings: ExtractionSettings,
) -> None:
    """Step entry point. `inputs` holds the bag of tile positions; `item` is unused."""
    (positions_file,) = inputs
    bag = read_bag(positions_file, with_feats=False)
    write_bag(output, extract_features(bag, extractor.get(), settings))


def extract_features(
    bag: Bag, extractor: Extractor, settings: ExtractionSettings
) -> Bag:
    """`bag` with features for every row."""
    n_pen_removed = None
    if settings.late_pen_kinds:
        bag, n_pen_removed = _swap_in_spares(bag, settings)
    elif bag.sampling is not None and bag.sampling.n_spare:
        bag = _without_spares(bag)
    rows, lookup = bag.distinct_tiles()
    if len(rows) == 0:
        raise ValueError("bag has no tiles to extract features from")

    if settings.late_pen_kinds and settings.stain_scope == "slide":
        raise ValueError("pen_after_stain can't be combined with stain.scope: slide")
    locations = _tile_locations(bag, rows)
    distinct_feats, n_stain_failed = _run_model(
        extractor,
        locations,
        settings,
        _slide_pen_masks(locations, bag.tile_size_um, settings),
        bag.tile_size_px,
    )
    if settings.stain_method != "none" and n_stain_failed:
        _logger.warning(
            f"{bag.patient.group_key if bag.patient else bag.slides[0].slide_id}: "
            f"stain normalisation failed for {n_stain_failed} of {len(rows)} tiles; "
            "their raw colours were used"
        )

    feats = np.zeros((len(bag), distinct_feats.shape[1]), dtype=distinct_feats.dtype)
    feats[bag.mask] = distinct_feats[lookup]
    stain = settings.stain_method if settings.stain_method != "none" else None
    return dataclasses.replace(
        bag,
        feats=feats,
        extractor=str(extractor.identifier),
        stain=stain,
        stain_failed=n_stain_failed,
        pen_after_stain_removed=n_pen_removed,
    )


def _without_spares(bag: Bag) -> Bag:
    """`bag` without its spare rows."""
    assert bag.sampling is not None
    n_spare = bag.sampling.n_spare
    return dataclasses.replace(
        bag.select(np.arange(len(bag) - n_spare)),
        sampling=dataclasses.replace(bag.sampling, n_spare=0),
    )


def _swap_in_spares(bag: Bag, settings: ExtractionSettings) -> tuple[Bag, int]:
    """Look at every sampled and spare tile as the model would see it, drop the
    sampled tiles with pen, and fill their places from the spares that have none
    (in order). Returns the bag, with the places filled, and how many sampled
    tiles were removed. Rows stay in raster order within each slide. If the spares
    run out, the bag is padded by repeating its tiles up to its original size."""
    n_spare = bag.sampling.n_spare if bag.sampling else 0
    n_sampled = len(bag) - n_spare

    rows, lookup = bag.distinct_tiles()
    flags = _classify(bag, rows, settings)
    row_flagged = np.zeros(len(bag), bool)
    row_flagged[np.flatnonzero(bag.mask)] = flags[lookup]

    sampled = np.arange(n_sampled)
    keep = sampled[~row_flagged[:n_sampled] | ~bag.mask[:n_sampled]]
    n_removed = n_sampled - len(keep)
    spares = np.arange(n_sampled, len(bag))
    replacements = spares[~row_flagged[spares]][:n_removed]
    chosen = np.concatenate([keep, replacements])
    chosen = chosen[np.lexsort((bag.tile_idx[chosen], bag.slide_idx[chosen]))]
    name = bag.patient.group_key if bag.patient else bag.slides[0].slide_id
    if len(chosen) < n_sampled:
        _logger.warning(
            f"{name}: {n_sampled - len(chosen)} pen tiles could not be replaced "
            "(no spare tiles left); repeating tiles to fill the bag"
        )
        chosen = np.resize(chosen, n_sampled) if len(chosen) else chosen
    if n_removed:
        _logger.info(
            f"{name}: removed {n_removed} of {n_sampled} tiles as "
            f"{'/'.join(settings.late_pen_kinds)} after stain normalisation"
        )

    result = bag.select(chosen)
    assert bag.sampling is not None or n_spare == 0
    if bag.sampling is not None:
        distinct, _ = result.distinct_tiles()
        per_slide = np.bincount(
            result.slide_idx[distinct], minlength=len(result.slides)
        )
        result = dataclasses.replace(
            result,
            sampling=dataclasses.replace(
                bag.sampling,
                n_unique=len(distinct),
                per_slide=per_slide.tolist(),
                n_spare=0,
            ),
        )
    return result, n_removed


def _classify(
    bag: Bag, rows: npt.NDArray[np.int64], settings: ExtractionSettings
) -> npt.NDArray[np.bool_]:
    """For each of the tiles at `rows`: whether it has pen after normalisation."""
    normaliser = _normaliser(settings)
    dataset = _TileImages(
        _tile_locations(bag, rows), None, normaliser, settings, flags_only=True
    )
    loader = DataLoader(
        dataset,
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        shuffle=False,
    )
    try:
        return np.concatenate([flags.numpy() for flags in loader])
    finally:
        dataset.close()


def _slide_pen_masks(
    locations: list[tuple[str, TilePosition]],
    tile_size_um: float,
    settings: ExtractionSettings,
) -> dict[str, SlidePenMask | None]:
    """The colour ink of every slide the tiles come from (found once per slide)."""
    if settings.pen_mask is None or not settings.pen_mask.colour:
        return {}
    return {
        cache_file: slide_pen_mask(cache_file, tile_size_um, settings.pen_mask)
        for cache_file in dict.fromkeys(cache_file for cache_file, _ in locations)
    }


def _normaliser(settings: ExtractionSettings) -> StainNormaliser | None:
    if settings.stain_method == "none":
        return None
    if settings.stain_reference is None:
        raise ValueError("stain normalisation needs a reference image")
    background = (
        (
            settings.background_cutoff,
            settings.mask_hole_px,
            settings.mask_outer_only,
        )
        if settings.mask_background or settings.stain_tissue_only
        else None
    )
    return load_normaliser(settings.stain_method, settings.stain_reference, background)


def prepare_tile(
    tile: Image.Image,
    normaliser: StainNormaliser | None,
    settings: ExtractionSettings,
    ink: np.ndarray | None = None,
) -> tuple[Image.Image, bool, bool]:
    """The tile as the model sees it, whether it was normalised (False: it could
    not be, and is raw), and whether it has pen of `settings.late_pen_kinds` once
    normalised. `ink`: the pixels of the slide's colour ink in this tile, if any.
    See the module docstring for the order of the work."""
    tile = tile.convert("RGB")
    background = None
    stain_only = None
    if settings.mask_background:
        background = background_mask(
            tile,
            settings.background_cutoff,
            settings.mask_hole_px,
            settings.mask_outer_only,
        )
    elif settings.stain_tissue_only:
        stain_only = background_mask(
            tile,
            settings.background_cutoff,
            settings.mask_hole_px,
            settings.mask_outer_only,
        )
    if settings.pen_mask is not None:
        black = black_ink(np.asarray(tile), settings.pen_mask)
        for found in (ink, black):
            if found is not None and found.any():
                background = found if background is None else background | found
    normalised = True
    if normaliser is not None:
        try:
            tile = (
                normaliser(tile)
                if background is None and stain_only is None
                else normaliser(tile, ~(background if background is not None else stain_only))
            )
        except StainFailure:
            normalised = False

    has_pen = False
    if settings.late_pen_kinds and settings.late_pen is not None:
        looked_at = _glass_for_masked(tile, background)
        has_pen = (
            pen_kind(looked_at, settings.late_pen, settings.late_pen_kinds) is not None
        )
    if background is not None:
        pixels = np.asarray(tile).copy()
        pixels[background] = _fill_colour(pixels, background, settings.mask_fill)
        tile = Image.fromarray(pixels, mode="RGB")
    return tile, normalised, has_pen


def _fill_colour(
    pixels: npt.NDArray[np.uint8], masked: npt.NDArray[np.bool_], fill: str
) -> npt.NDArray[np.uint8] | int:
    """The value masked pixels are set to (see `ExtractionSettings.mask_fill`)."""
    if fill == "black":
        return 0
    if fill == "white":
        return 255
    if fill == "tissue":
        if masked.all():
            return 255
        return pixels[~masked].reshape(-1, 3).mean(axis=0).round().astype(np.uint8)
    raise ValueError(f"unknown mask_fill {fill!r}")


def _glass_for_masked(tile: Image.Image, background: np.ndarray | None) -> Image.Image:
    """`tile` with the masked pixels white, so they can't look like ink."""
    if background is None:
        return tile
    pixels = np.asarray(tile).copy()
    pixels[background] = 255
    return Image.fromarray(pixels, mode="RGB")


def _tile_locations(
    bag: Bag, rows: npt.NDArray[np.int64]
) -> list[tuple[str, TilePosition]]:
    """(cache file, position) of each row's tile image."""
    locations = []
    for row in rows:
        slide = bag.slides[bag.slide_idx[row]]
        if slide.cache_file is None:
            raise ValueError(
                f"slide {slide.slide_id} has no tile cache; run the tile step for it"
            )
        x, y = bag.coords_slide[row]
        locations.append((slide.cache_file, (float(x), float(y))))
    return locations


def _run_model(
    extractor: Extractor,
    locations: list[tuple[str, TilePosition]],
    settings: ExtractionSettings,
    pen_masks: dict[str, SlidePenMask | None] | None = None,
    tile_size_px: int = 224,
) -> tuple[npt.NDArray[np.float16], int]:
    """Features for each location, in order, as float16 (as STAMP stores them),
    and how many tiles the stain normaliser had to leave raw."""
    dataset = _TileImages(
        locations,
        extractor.transform,
        _normaliser(settings),
        settings,
        pen_masks=pen_masks,
        tile_size_px=tile_size_px,
        slide_stains=_slide_stains(locations, settings, pen_masks or {}, tile_size_px),
    )
    loader = DataLoader(
        dataset,
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        shuffle=False,
        pin_memory=settings.device.startswith("cuda"),
    )
    batches = []
    n_failed = 0
    try:
        with torch.inference_mode():
            for tiles, normalised in loader:
                n_failed += int((~normalised).sum())
                batches.append(extractor.model(tiles.to(settings.device)).half().cpu())
    finally:
        dataset.close()
    return torch.cat(batches).numpy(), n_failed


class _TileImages(Dataset):
    """Transformed tile images, read from the tile cache and prepared (see
    `prepare_tile`), with a flag that is False for a tile the stain normaliser had
    to leave as it was. With `flags_only`: just whether each tile has pen."""

    def __init__(
        self,
        locations: list[tuple[str, TilePosition]],
        transform,
        normaliser: StainNormaliser | None,
        settings: ExtractionSettings,
        *,
        flags_only: bool = False,
        pen_masks: dict[str, SlidePenMask | None] | None = None,
        tile_size_px: int = 224,
        slide_stains: dict[str, StainNormaliser] | None = None,
    ) -> None:
        self._slide_stains = slide_stains or {}
        self._locations = locations
        self._transform = transform
        self._normaliser = normaliser
        self._settings = settings
        self._flags_only = flags_only
        self._pen_masks = pen_masks or {}
        self._tile_size_px = tile_size_px
        self._reader = TileReader()

    def __len__(self) -> int:
        return len(self._locations)

    def __getitem__(self, index: int):
        cache_file, position = self._locations[index]
        slide_ink = self._pen_masks.get(cache_file)
        ink = (
            None
            if slide_ink is None
            else slide_ink.for_tile(position, self._tile_size_px)
        )
        tile, normalised, has_pen = prepare_tile(
            self._reader.read(cache_file, position),
            self._slide_stains.get(cache_file, self._normaliser),
            self._settings,
            ink,
        )
        if self._flags_only:
            return has_pen
        return self._transform(tile), normalised

    def close(self) -> None:
        self._reader.close()


_SLIDE_STAINS: dict[tuple, StainNormaliser] = {}


def _cannot_normalise(tile: Image.Image, valid=None) -> Image.Image:
    raise StainFailure("the slide's stain could not be estimated")


def _slide_stains(
    locations: list[tuple[str, TilePosition]],
    settings: ExtractionSettings,
    pen_masks: dict[str, SlidePenMask | None],
    tile_size_px: int,
) -> dict[str, StainNormaliser]:
    """With `stain_scope: slide`: for each slide the tiles come from, the stain
    normaliser fitted on `stain_slide_tiles` random tiles of the slide (found once
    per process). Glass, ink (the pen mask) and, as `rbc` says, red blood cells are
    left out of the estimate. A slide it fails for gets a normaliser that raises
    `StainFailure`, so its tiles are used raw and counted."""
    if settings.stain_scope != "slide" or settings.stain_method != "macenko":
        return {}
    reference = _normaliser(settings)
    assert isinstance(reference, Macenko)
    target = None
    if settings.rbc == "normalise":
        if settings.rbc_reference is None:
            raise ValueError("rbc normalise needs an rbc_reference")
        target = RbcColour.from_image(Image.open(settings.rbc_reference))
    fitted: dict[str, StainNormaliser] = {}
    for cache_file in dict.fromkeys(cache for cache, _ in locations):
        key = (cache_file, settings)
        if key not in _SLIDE_STAINS:
            try:
                _SLIDE_STAINS[key] = _fit_slide_stain(
                    cache_file, settings, reference, target, pen_masks.get(cache_file), tile_size_px
                )
            except StainFailure as error:
                _logger.warning(f"{cache_file}: {error}; its tiles are not stain normalised")
                _SLIDE_STAINS[key] = _cannot_normalise
        fitted[cache_file] = _SLIDE_STAINS[key]
    return fitted


def _fit_slide_stain(
    cache_file: str,
    settings: ExtractionSettings,
    reference: Macenko,
    target: RbcColour | None,
    slide_ink: SlidePenMask | None,
    tile_size_px: int,
) -> SlideMacenko:
    from stamp.preprocessing.slides.tile_cache import read_tile_positions

    positions = read_tile_positions(Path(cache_file))
    rng = np.random.default_rng(zlib.crc32(cache_file.encode()))
    chosen = rng.choice(
        len(positions), min(settings.stain_slide_tiles, len(positions)), replace=False
    )
    reader = TileReader()

    def tiles():
        for index in chosen:
            position = (float(positions[index][0]), float(positions[index][1]))
            tile = reader.read(cache_file, position).convert("RGB")
            unusable = background_mask(
                tile, settings.background_cutoff, settings.mask_hole_px, False
            )
            ink = None if slide_ink is None else slide_ink.for_tile(position, tile_size_px)
            black = (
                black_ink(np.asarray(tile), settings.pen_mask)
                if settings.pen_mask is not None
                else None
            )
            for found in (ink, black):
                if found is not None and found.any():
                    unusable = unusable | found
            yield np.asarray(tile), unusable

    try:
        tissue, blood = collect_slide_pixels(tiles(), settings.rbc)
    finally:
        reader.close()
    return SlideMacenko(reference, tissue, settings.rbc, blood, target)
