"""Per-tile quality rules: tiles that are artefacts rather than tissue (see `TileQualityRule`).

Every rule is a threshold on one measurement of the raw tile, so a tile's reason for removal is always one
named number that can be shown next to it. `measure` gives all numbers once (the same ones are written to the
per-tile table of the `filter` step), `reason` turns them into the first rule that fails.

The thresholds were tuned on top-attribution tiles of the 219-patient colorectal LNM set (see the chat write-ups
of that work); a rule is only here if it was checked for false positives on tiles it should keep.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage

from stamp.preprocessing.slides.filters import he_pixels

# Reasons, as shown in logs, overviews and the per-tile table.
BLACK = "black ink"
BLUR = "blurred"
FLAT = "flat colour"
DARK = "dark wash"
RED = "red wash"
LINE = "black line"
BLUE_INK = "blue ink"


class TileQualityRule(BaseModel):
    """Remove tiles that are artefacts: smears, flat fluid, dark or red washes, black fibres and heavy blue/teal ink.

    Used as `filters.tile_quality` (the `filter` step, on the raw tile). `tile_quality: {}` uses the defaults
    below, set a threshold to `null` to switch that rule off.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_black: float | None = Field(default=0.005, ge=0, le=1)
    """Black ink / folds / tile edges: share of very dark (max RGB < 60), near-neutral pixels."""

    min_texture: float | None = Field(default=1.7, gt=0)
    """Out-of-focus or smeared tissue: mean fine-detail energy (|grey - blur(grey, 1.2)|) inside the eroded
    stained region. Smears are about 1-2.5, normal tissue 4-20."""

    max_flat: float | None = Field(default=0.9, gt=0, le=1)
    """Flat uniform colour (pink fluid or glass with specks and cracks): share of pixels within 28 grey
    levels of the tile's median colour. Flat tiles are 0.93-1.0, tissue at most 0.9."""

    min_white_point: int | None = Field(default=165, gt=0, lt=256)
    """Dark wash over the tile: the 99th percentile of the brightest channel. Normal tiles 208-255."""

    red_wash: bool = True
    """Red pen wash: more than half the tile deep red, no hematoxylin purple, a red-tinted white point."""

    black_line: bool = True
    """Black fibres, lines and flecks: strictly neutral very dark structure of at least 0.15 % of the tile
    and 14 px in length."""

    max_blue_ink: float | None = Field(default=0.45, gt=0, le=1)
    """Heavy blue/teal pen ink: share of the tile covered by `blue_teal_ink`. Less than that is better
    whitened (`pen_mask.blue_teal`) than dropped."""


def _hsv(a: npt.NDArray[np.uint8]):
    a = a.astype(np.float32) / 255
    mx, mn = a.max(-1), a.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = (
        np.where(
            mx == r,
            ((g - b) / d) % 6,
            np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4),
        )
        * 60
    )
    return h, np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0), mx


def _components(m: npt.NDArray[np.bool_], min_area: int) -> npt.NDArray[np.bool_]:
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    area = ndimage.sum(m, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.flatnonzero(area >= min_area))


def blue_teal_ink(tile: Image.Image | npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Blue and teal pen ink, widened by 3 px. Teal/cyan (hue 160-215) counts from 6 px up; true blue
    (215-255) only as blobs of 40+ px, because single bluish pixels inside dark hematoxylin tissue are
    nuclei. Purple (hue above 255) is never touched."""
    a = np.asarray(tile.convert("RGB") if isinstance(tile, Image.Image) else tile)
    h, s, v = _hsv(a)
    teal = _components((h > 160) & (h <= 215) & (s > 0.15) & (v > 0.15), 6)
    blue = _components((h > 215) & (h <= 255) & (s > 0.15) & (v > 0.15), 40)
    return ndimage.binary_dilation(teal | blue, iterations=3)


def measure(tile: Image.Image) -> dict[str, float]:
    """All measurements the rules use, on the raw tile (fractions are of the tile's pixels)."""
    img = tile.convert("RGB")
    a = np.asarray(img)
    af = a.astype(np.float32)
    mx, mn = af.max(-1), af.min(-1)
    grey = af.mean(-1)

    black = float(((mx < 60) & ((mx - mn) < 0.25 * np.maximum(mx, 1) + 8)).mean())

    he = he_pixels(img)
    inner = ndimage.binary_erosion(
        ndimage.binary_opening(he, iterations=2), iterations=6
    )
    texture = (
        float(np.abs(grey - ndimage.gaussian_filter(grey, 1.2))[inner].mean())
        if inner.sum() >= 400
        else float("nan")
    )

    h, s, v = _hsv(a)
    red = (((h >= 345) | (h <= 15)) & (s > 0.55) & (v > 0.35)).mean()
    purple = ((h >= 235) & (h <= 335) & (s > 0.15) & (v < 0.85)).mean()
    neutral_dark = (mx < 90) & ((mx - mn) < 14)
    lab, n = ndimage.label(ndimage.binary_dilation(neutral_dark, iterations=1))
    extent = 0
    for sl in ndimage.find_objects(lab) if n else []:
        extent = max(extent, sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)

    return {
        "he_fraction": float(he.mean()),
        "black": black,
        "texture": texture,
        "flat": float(
            (np.abs(af - np.median(af.reshape(-1, 3), 0)).max(-1) < 28).mean()
        ),
        "white_point": float(np.percentile(mx, 99)),
        "red": float(red),
        "purple": float(purple),
        "green_p99": float(np.percentile(af[..., 1], 99)),
        "neutral_dark": float(neutral_dark.mean()),
        "neutral_dark_len": float(extent),
        "blue_ink": float(blue_teal_ink(a).mean()),
    }


def reason(m: dict[str, float], rule: TileQualityRule) -> str | None:
    """The first rule that removes a tile with measurements `m`, None if it stays."""
    if rule.max_black is not None and m["black"] > rule.max_black:
        return BLACK
    if (
        rule.min_texture is not None and m["texture"] < rule.min_texture
    ):  # nan: not enough tissue to judge, kept
        return BLUR
    if rule.max_flat is not None and m["flat"] > rule.max_flat:
        return FLAT
    if rule.min_white_point is not None and m["white_point"] < rule.min_white_point:
        return DARK
    if rule.red_wash and m["red"] > 0.5 and m["purple"] < 0.02 and m["green_p99"] < 170:
        return RED
    if rule.max_blue_ink is not None and m["blue_ink"] >= rule.max_blue_ink:
        return BLUE_INK
    if rule.black_line and m["neutral_dark"] >= 0.0015 and m["neutral_dark_len"] >= 14:
        return LINE
    return None


def white_share(tile: Image.Image | npt.NDArray[np.uint8]) -> float:
    """Share of near-white pixels (all channels above 235), e.g. glass or masked ink, of a tile as the model sees it."""
    a = np.asarray(tile.convert("RGB") if isinstance(tile, Image.Image) else tile)
    return float((a.min(-1) > 235).mean())
