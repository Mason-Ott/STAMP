"""Tile filters that run on the images in the tile cache, after tiling.

STAMP's tiler already rejects background (`brightness_cutoff`, `canny_cutoff`).
These catch what it lets through: pen marks, and tiles that are mostly glass.
They live outside `tiling.py` because that file's source is hashed into every
tile-cache key, so editing it would invalidate all existing caches.
"""

from collections.abc import Collection
from typing import Literal, get_args

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict
from scipy import ndimage

PenKind = Literal["black pen", "blue pen", "green pen", "red pen"]
PEN_KINDS: tuple[PenKind, ...] = get_args(PenKind)

Level = tuple[float, float]
"""(ratio, fraction): a tile is removed if at least `fraction` of its pixels have
a colour ratio above `ratio`. A mild tint has to cover much of the tile, a strong
colour only a little."""


class PenRule(BaseModel):
    """What counts as pen ink. The defaults are tuned on the project's slides.

    Pixels are compared by channel ratios, not differences, so a tint counts the
    same on dark and pale ink. Tissue is mostly red and pink, so red is the channel
    the others are compared with. Every channel gets +1 before dividing.

    black  pixel: R, G, B all below a cutoff with a spread between channels of at
           most `max_chroma`.
    blue   pixel: blue / max(red, green) above the ratio.
    green  pixel: green / red above the ratio, and blue / green at most
           `green_max_blue` (teal ink counts, blue ink does not).
    red    pixel: red / (green + blue) above the ratio.
    cool   pixel: (green + blue) / red above the ratio, i.e. red is low against the
           other two. The tile is called blue or green by those pixels' balance.

    Pixels whose brightest channel is below `min_value` are ignored for blue, green,
    red and cool (very dark ones belong to the black rule).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    black_levels: tuple[tuple[int, float], ...] = ((55, 0.12),)
    """(dark cutoff, fraction): removed if this share of pixels is black."""
    max_chroma: int = 30
    blue_levels: tuple[Level, ...] = ((1.8, 0.25), (2.0, 0.01))
    green_levels: tuple[Level, ...] = ((1.3, 0.10), (1.8, 0.01))
    cool_levels: tuple[Level, ...] = ((2.4, 0.25), (3.0, 0.03))
    red_levels: tuple[Level, ...] = ((4.0, 0.1), (6.0, 0.03))
    green_max_blue: float = 1.25
    min_value: int = 30


class PenGrowRule(BaseModel):
    """Looser colour tests used to follow a pen stroke into its pale parts.

    A stroke fades from dark to light and bleeds past its edge, so the pale parts
    fail the strict `PenRule` levels. Tiles flagged by the strict rule are seeds;
    a neighbouring tile joins them if enough of its pixels pass the loose test of
    the same kind, repeating until no more join (see `steps/filtering.py`). Tissue
    that is only a little blue or red is not removed unless it touches a stroke.
    Black ink is not grown: dark folds look like it.

    Tests (R, G, B of a 4x smaller copy; glass is never counted):
    blue / green  R is the lowest channel by a margin: min(G, B) > `cool_ratio` * R
                  (H&E tissue is red or pink, so it almost never is). Dark pixels
                  (mean below `dark_mean`) only need B > 1.25 * R, which catches the
                  navy edge of a stroke over tissue. Called blue or green by B / G
                  against `PenRule.green_max_blue`.
    red           both G and B below `red_ratio` * R (red ink over purple or white
                  has low blue; pink eosin keeps some).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cool_ratio: float = 1.08
    cool_fraction: float = 0.03
    """Share of a tile's pixels that must pass the cool test (thin edges are few)."""
    dark_mean: int = 130
    red_ratio: float = 0.6
    red_fraction: float = 0.10
    max_value: int = 235
    """Pixels with a mean above this are glass and never count."""
    blue_min_green: float | None = 0.8
    """The strict blue levels of `PenRule` also need G >= this * R per pixel. Dark
    purple tissue (dense nuclei) has blue well above red but little green and
    otherwise trips the 1%-of-pixels level (a whole slide, LNM_C0035, was flagged);
    blue ink keeps its green. None: off."""
    dark_blue_fraction: float | None = 0.02
    """A tile with at least this share of dark navy pixels (B above 1.5 * R, G not
    below R, mean below 140) is a seed itself, even if the strict `PenRule` levels
    miss it: ink along a tissue edge is thin and dull. Rare in clean slides.
    None: off."""
    navy_fraction: float = 0.05
    """A tile with at least this share of large-scale navy pixels (B above 2 * R,
    G at least 0.85 * R, mean below 85) is a seed too: blue ink over red tissue or
    blood turns dark navy with little green, which the colour-ratio levels miss.
    Dark nuclei are excluded by the B / R and G / R conditions."""
    shift_ratio: float = 1.3
    shift_fraction: float = 0.15
    """A neighbouring tile joins a blue stroke when at least `shift_fraction` of its
    tissue pixels have a B / R above `shift_ratio` times the slide's own median
    B / R of tissue (and above 1.05): ink over tissue shifts the tissue towards
    blue. Relative to the slide, so dark or purple slides are not caught; pixels with
    a mean below 70 are ignored (their ratios are noise)."""


def dark_blue_seed(tile: Image.Image, rule: PenRule, grow: PenGrowRule) -> bool:
    """Whether `tile` has enough dark navy pixels to start a stroke (see
    `PenGrowRule.dark_blue_fraction`)."""
    rgb = np.asarray(tile.convert("RGB").reduce(4)).astype(np.float32)
    r, g, b = (rgb[..., i] + 1 for i in range(3))
    navy = (
        (b > 1.5 * r)
        & (g >= r)
        & (rgb.mean(axis=-1) < 140)
        & (rgb.max(axis=-1) >= rule.min_value)
    )
    if (
        grow.dark_blue_fraction is not None
        and float(navy.mean()) >= grow.dark_blue_fraction
    ):
        return True
    deep = (
        (b > 2.0 * r)
        & (g >= 0.85 * r)
        & (rgb.mean(axis=-1) < 85)
        & (rgb.max(axis=-1) >= rule.min_value)
    )
    return float(deep.mean()) >= grow.navy_fraction


def blue_shift_tiles(smalls: list[np.ndarray], grow: PenGrowRule) -> np.ndarray:
    """For the 4x reduced tiles `smalls` (H x W x 3 uint8) of one slide: which ones
    are shifted towards blue against the slide's own tissue (see
    `PenGrowRule.shift_ratio`)."""
    ratios, tissue = [], []
    for rgb in smalls:
        f = rgb.astype(np.float32)
        ratios.append((f[..., 2] + 1) / (f[..., 0] + 1))
        mean = f.mean(axis=-1)
        tissue.append((mean < 215) & (mean >= 70))  # very dark pixels give noisy ratios
    pooled = np.concatenate([r[t] for r, t in zip(ratios, tissue)] or [np.zeros(0)])
    if len(pooled) < 1000:
        return np.zeros(len(smalls), dtype=bool)
    limit = max(grow.shift_ratio * float(np.median(pooled)), 1.05)
    return np.array(
        [
            bool(t.any()) and float(((r > limit) & t).sum() / t.size) >= grow.shift_fraction
            for r, t in zip(ratios, tissue)
        ]
    )


def weak_pen_kinds(
    tile: Image.Image,
    rule: PenRule,
    grow: PenGrowRule,
    kinds: Collection[PenKind] = ("blue pen", "green pen", "red pen"),
) -> frozenset[PenKind]:
    """The kinds of ink in `tile` by the loose tests of `grow`."""
    rgb = np.asarray(tile.convert("RGB").reduce(4)).astype(np.float32)
    mean = rgb.mean(axis=-1)
    usable = (rgb.max(axis=-1) >= rule.min_value) & (mean < grow.max_value)
    r, g, b = (rgb[..., i] + 1 for i in range(3))
    found: set[PenKind] = set()
    cool = usable & (
        (np.minimum(g, b) > grow.cool_ratio * r)
        | ((mean < grow.dark_mean) & (np.minimum(g, b) >= 0.95 * r) & (b > 1.25 * r))
    )
    if float(cool.mean()) >= grow.cool_fraction:
        blue_heavy = b[cool].mean() / g[cool].mean() > rule.green_max_blue
        found.add("blue pen" if blue_heavy else "green pen")
    red = usable & (b < grow.red_ratio * r) & (g < grow.red_ratio * r) & (r > 60)
    if float(red.mean()) >= grow.red_fraction:
        found.add("red pen")
    return frozenset(found & set(kinds))


def pen_kind(
    tile: Image.Image,
    rule: PenRule,
    kinds: Collection[PenKind] = PEN_KINDS,
    blue_min_green: float | None = None,
) -> PenKind | None:
    """The kind of pen that should get the tile removed, else None.

    Decided on a 4x smaller copy: enough for a fraction, and faster. If several
    rules trigger, the one furthest past its limit names the tile. Only `kinds`
    count: a tile with only other ink gets None. With `blue_min_green` a blue
    pixel also needs G >= `blue_min_green` * R: dark nuclei and dense dark tissue
    have little green, ink does not (see `PenGrowRule.blue_min_green`).
    """
    rgb = np.asarray(tile.convert("RGB").reduce(4)).astype(np.int16)
    brightest = rgb.max(axis=-1)
    chroma = brightest - rgb.min(axis=-1)
    low_chroma = chroma <= rule.max_chroma
    # +1 so a zero channel can't divide; very dark pixels are the black rule's
    r, g, b = (rgb[..., i].astype(np.float32) + 1 for i in range(3))
    coloured = brightest >= rule.min_value

    # (kind, share of pixels passing, share needed)
    checks: list[tuple[PenKind, float, float]] = [
        ("black pen", float(((brightest < cutoff) & low_chroma).mean()), fraction)
        for cutoff, fraction in rule.black_levels
    ]
    blue_ratio = b / np.maximum(r, g)
    enough_green = (
        g >= blue_min_green * r if blue_min_green is not None else np.ones_like(coloured)
    )
    checks += [
        ("blue pen", float(((blue_ratio > ratio) & coloured & enough_green).mean()), fraction)
        for ratio, fraction in rule.blue_levels
    ]
    teal_or_green = b / g <= rule.green_max_blue
    green_ratio = g / r
    checks += [
        (
            "green pen",
            float(((green_ratio > ratio) & teal_or_green & coloured).mean()),
            fraction,
        )
        for ratio, fraction in rule.green_levels
    ]
    red_ratio = r / (g + b)
    checks += [
        ("red pen", float(((red_ratio > ratio) & coloured).mean()), fraction)
        for ratio, fraction in rule.red_levels
    ]
    # Tissue is red or pink, so a pixel with little red against its blue + green is
    # probably ink. It is called blue or green by its blue/green balance.
    cool_ratio = (g + b) / r
    for ratio, fraction in rule.cool_levels:
        passing = (cool_ratio > ratio) & coloured
        share = float(passing.mean())
        if share >= fraction:
            blue_heavy = b[passing].mean() / g[passing].mean() > rule.green_max_blue
            checks.append(("blue pen" if blue_heavy else "green pen", share, fraction))
    triggered = [
        (share / limit, kind)
        for kind, share, limit in checks
        if share >= limit and kind in kinds
    ]
    return max(triggered)[1] if triggered else None


def background_mask(
    tile: Image.Image, cutoff: int, fill_holes_px: int = 0, outer_only: bool = False
) -> np.ndarray:
    """Height x width bool array, True where the tile is background (glass).

    A pixel is background if its grey value is at least `cutoff`. Background
    patches of fewer than `fill_holes_px` pixels are not counted as background
    (pale lumen, fat or a bubble inside tissue stay tissue), so only the real
    glass areas are masked. With `outer_only`, only background patches that touch
    the tile border count: background fully enclosed by tissue (lumen, a pale
    area inside a tumour) stays tissue, whatever its size.
    """
    grey = np.asarray(tile.convert("L"))
    background = grey >= cutoff
    if fill_holes_px > 0 and background.any():
        labels, n_patches = ndimage.label(background)
        sizes = np.bincount(labels.ravel(), minlength=n_patches + 1)
        small = sizes < fill_holes_px
        small[0] = False  # label 0 is the tissue
        background &= ~small[labels]
    if outer_only and background.any():
        labels, n_patches = ndimage.label(background)
        edge = np.unique(
            np.concatenate(
                [labels[0], labels[-1], labels[:, 0], labels[:, -1]]
            )
        )
        touches = np.zeros(n_patches + 1, dtype=bool)
        touches[edge] = True
        touches[0] = False
        background &= touches[labels]
    return background


# Colour content: which pixels look like H&E, and which look like red blood cells

HE_MIN_SATURATION = 0.12
HE_MIN_VALUE = 0.2
HE_HUE_FROM = 0.70
HE_HUE_TO = 0.04
"""A pixel is H&E-coloured if its hue is in the pink/red/purple range (from
`HE_HUE_FROM` round through red to `HE_HUE_TO`, hue 0-1) with some saturation.
Blue and green ink, grey, black and glass are not."""

RBC_MIN_SATURATION = 0.50
RBC_MIN_VALUE = 0.35
RBC_HUE_TO = 0.035
RBC_HUE_FROM = 0.96
RBC_RED_OVER_BLUE = 1.6


def _hue_sat_val(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    value = a.max(-1)
    span = value - a.min(-1)
    saturation = np.where(value > 0, span / np.maximum(value, 1e-6), 0.0)
    safe = np.maximum(span, 1e-6)
    hue = np.where(
        value == r,
        ((g - b) / safe) % 6,
        np.where(value == g, (b - r) / safe + 2, (r - g) / safe + 4),
    )
    return np.where(span > 0, hue / 6.0, 0.0), saturation, value


def he_pixels(tile: Image.Image | np.ndarray) -> np.ndarray:
    """Boolean (h, w): pixels with a pink, red or purple hue and some saturation."""
    rgb = np.asarray(tile.convert("RGB") if isinstance(tile, Image.Image) else tile)
    hue, sat, val = _hue_sat_val(rgb)
    return (
        ((hue >= HE_HUE_FROM) | (hue <= HE_HUE_TO))
        & (sat > HE_MIN_SATURATION)
        & (val > HE_MIN_VALUE)
    )


def he_fraction(tile: Image.Image) -> float:
    """Share of the tile's pixels that are H&E-coloured (see `he_pixels`). Near 0 for
    glass, black-and-white and blue/green-only tiles."""
    return float(he_pixels(tile).mean())


def rbc_pixels(tile: Image.Image | np.ndarray, min_px: int = 0) -> np.ndarray:
    """Boolean (h, w): saturated red pixels, i.e. red blood cells (eosin is pinker
    and paler). Specks thinner than 2 pixels are removed, and so are spots of fewer
    than `min_px` touching pixels (also diagonally)."""
    rgb = np.asarray(tile.convert("RGB") if isinstance(tile, Image.Image) else tile)
    hue, sat, val = _hue_sat_val(rgb)
    red = (
        ((hue <= RBC_HUE_TO) | (hue >= RBC_HUE_FROM))
        & (sat > RBC_MIN_SATURATION)
        & (val > RBC_MIN_VALUE)
        & (rgb[..., 0].astype(np.float32) > RBC_RED_OVER_BLUE * rgb[..., 2])
    )
    red = ndimage.binary_opening(red, structure=np.ones((2, 2)))
    if min_px > 1 and red.any():
        labels, _ = ndimage.label(red, structure=np.ones((3, 3)))
        red &= np.bincount(labels.ravel())[labels] >= min_px
    return red
