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

from stamp.preprocessing.slides.filters import he_colours
from stamp.preprocessing.slides.image_ops import (
    at_least,
    blur,
    darkest_brightest,
    dilate,
    erode,
    hsv,
    parts,
    percentile,
)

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


def blue_teal_ink(tile: Image.Image | npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Blue and teal pen ink, widened by 3 px. Teal/cyan (hue 160-215) counts from 6 px up; true blue
    (215-255) only as blobs of 40+ px, because single bluish pixels inside dark hematoxylin tissue are
    nuclei. Purple (hue above 255) is never touched."""
    a = np.asarray(tile.convert("RGB") if isinstance(tile, Image.Image) else tile)
    return _blue_teal(*hsv(a))


def _blue_teal(h, s, v) -> npt.NDArray[np.bool_]:
    lit = (s > 0.15) & (v > 0.15)
    teal = at_least((h > 160) & (h <= 215) & lit, 6)
    blue = at_least((h > 215) & (h <= 255) & lit, 40)
    return dilate(teal | blue, 3)


def _share(mask: npt.NDArray[np.bool_]) -> float:
    return np.count_nonzero(mask) / mask.size


def measure(tile: Image.Image) -> dict[str, float]:
    """All measurements the rules use, on the raw tile (fractions are of the tile's pixels)."""
    a = np.asarray(tile.convert("RGB"))
    af = a.astype(np.float32)
    darkest, brightest = darkest_brightest(a)
    chroma = brightest - darkest
    h, s, v = hsv(a)

    black = (brightest < 60) & (
        chroma < 0.25 * np.maximum(brightest, 1).astype(np.float32) + 8
    )

    he = he_colours(h, s, v)
    inner = erode(dilate(erode(he, 2), 2), 6)
    grey = (af[..., 0] + af[..., 1] + af[..., 2]) / 3
    texture = (
        float(np.abs(grey - blur(grey, 1.2))[inner].mean())
        if np.count_nonzero(inner) >= 400
        else float("nan")
    )

    flat = np.ones(he.shape, bool)
    for channel in range(3):
        flat &= np.abs(af[..., channel] - percentile(a[..., channel], 50)) < 28

    red = ((h >= 345) | (h <= 15)) & (s > 0.55) & (v > 0.35)
    purple = (h >= 235) & (h <= 335) & (s > 0.15) & (v < 0.85)
    neutral_dark = (brightest < 90) & (chroma < 14)
    extent = 0
    if neutral_dark.any():
        _, stats = parts(dilate(neutral_dark, 1))
        extent = stats[1:, 2:4].max()  # the longest side of a part

    return {
        "he_fraction": _share(he),
        "black": _share(black),
        "texture": texture,
        "flat": _share(flat),
        "white_point": percentile(brightest, 99),
        "red": _share(red),
        "purple": _share(purple),
        "green_p99": percentile(a[..., 1], 99),
        "neutral_dark": _share(neutral_dark),
        "neutral_dark_len": float(extent),
        "blue_ink": _share(_blue_teal(h, s, v)),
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
