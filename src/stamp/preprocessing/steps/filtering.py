"""Step `filter`: a slide's tile positions -> the positions of the tiles worth keeping.

Reads each tile's image from the tile cache and removes pen marks and tiles that
are mostly glass (see `FiltersConfig`). The tile cache is not touched, so it stays
shared with plain `stamp preprocess` and with runs that filter differently. Every
later step sees only the tiles kept here.

Filters run in a fixed order and a tile counts for the first one that removes it:
pen ink, tiles next to pen ink (`pen_dilation`), pale parts of a stroke
(`pen_grow`), then low tissue, then the tile's quality. The counts per reason are kept on the slide's
`SlideInfo.filtered`, logged, and drawn in an overview (`save_visualisations`).
"""

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from stamp.preprocessing.data.bags import Bag, read_bag, write_bag
from stamp.preprocessing.data.clinical import Slide
from stamp.preprocessing.pipeline.config import FiltersConfig
from stamp.preprocessing.slides.overview import save_filter_overview
from stamp.preprocessing.slides.filters import (
    background_mask,
    blue_shift_tiles,
    dark_blue_seed,
    he_fraction,
    pen_kind,
    weak_pen_kinds,
)
from stamp.preprocessing.slides.pen_mask import ink_mask, slide_pen_mask
from stamp.preprocessing.slides.tile_cache import TileReader
from stamp.preprocessing.slides.rules_size import rules_copy
from stamp.preprocessing.slides.tile_quality import measure, reason as quality_reason
from stamp.preprocessing.steps.sample import tissue_fraction

_logger = logging.getLogger("stamp")

LOW_TISSUE = "low tissue"
LOW_COLOUR = "low H&E colour"
TOO_LITTLE_TISSUE = "too little tissue"
PEN_DILATION = "pen dilation"
PEN_KINDS = ("black pen", "blue pen", "green pen", "red pen")
SHIFT_REACH_TILES = 2
"""How far (in tiles) blue-shifted tissue is followed from blue ink already found."""


@dataclass(frozen=True)
class FilterSettings:
    filters: FiltersConfig
    overview_dir: Path | None
    """Where to save a thumbnail per slide with its removed tiles (None: don't)."""
    overview_max_dimension: int


def run(
    slide: Slide, inputs: list[Path], output: Path, *, settings: FilterSettings
) -> None:
    """Step entry point. `inputs` holds the slide's tile positions."""
    (positions_file,) = inputs
    bag = read_bag(positions_file, with_feats=False)
    table: list[dict] | None = [] if settings.overview_dir is not None else None
    filtered, removed = filter_bag(bag, settings.filters, table)
    write_bag(output, filtered)
    if table:
        _save_tile_table(settings.overview_dir / f"{slide.file_stem}.tiles.csv", table)

    counts = {reason: len(rows) for reason, rows in removed.items()}
    _logger.info(
        f"{slide.slide_id}: kept {len(filtered)} of {len(bag)} tiles"
        + "".join(f", {n} {reason}" for reason, n in counts.items())
    )
    if len(filtered) == 0:
        _logger.warning(f"every tile of {slide.path} was filtered out")
    if settings.overview_dir is not None:
        _save_overview(
            settings.overview_dir / f"{slide.file_stem}.png", bag, removed, settings
        )


def filter_bag(
    bag: Bag, filters: FiltersConfig, table: list[dict] | None = None
) -> tuple[Bag, dict[str, np.ndarray]]:
    """`bag` (one slide) without the tiles the filters remove, and the removed
    rows of `bag` by reason (only reasons that removed something). With `table`,
    one dict per tile is appended to it: x, y (slide coordinates, um), the reason
    ('' if kept) and the measurements taken for it."""
    (slide,) = bag.slides
    if slide.cache_file is None:
        raise ValueError(f"{slide.slide_id}: filtering needs the slide's tile cache")

    slide_ink = (
        slide_pen_mask(slide.cache_file, bag.tile_size_um, filters.pen_mask)
        if filters.min_tissue_after_masking is not None
        and filters.pen_mask is not None
        else None
    )
    reasons: list[str | None] = []
    weak: list[frozenset[str]] = []
    smalls: list[np.ndarray] = []
    reader = TileReader()
    try:
        for x, y in bag.coords_slide.tolist():
            tile = rules_copy(reader.read(slide.cache_file, (x, y)))
            measures: dict[str, float] = {}
            ink = slide_ink and slide_ink.for_tile((x, y), tile.width)
            reason = classify(tile, filters, measures, ink)
            if table is not None:
                table.append({"x": x, "y": y, "reason": reason or "", **measures})
            if (
                filters.pen is not None
                and filters.pen_grow is not None
                and (reason is None or reason == LOW_TISSUE)
                and dark_blue_seed(tile, filters.pen, filters.pen_grow)
            ):
                reason = "blue pen"
            reasons.append(reason)
            if filters.pen is not None and filters.pen_grow is not None:
                weak.append(
                    frozenset(weak_pen_kinds(tile, filters.pen, filters.pen_grow))
                    if reason is None or reason == LOW_TISSUE
                    else frozenset()
                )
                smalls.append(np.asarray(tile.convert("RGB").reduce(4)))
    finally:
        reader.close()

    if filters.pen_grow is not None:
        reasons = grow_pen(reasons, weak, bag.coords_slide, bag.tile_size_um)
        if filters.pen is not None:
            reasons = grow_shifted(
                reasons,
                blue_shift_tiles(smalls, filters.pen_grow),
                bag.coords_slide,
                bag.tile_size_um,
                rings=SHIFT_REACH_TILES,
            )

    if filters.pen_dilation:
        reasons = _dilate_pen(
            reasons,
            bag.coords_slide,
            reach_um=filters.pen_dilation * bag.tile_size_um,
        )
    if table is not None:
        for row, reason in zip(table, reasons, strict=True):
            row["reason"] = reason or ""
    reason_of = np.array([r or "" for r in reasons])
    keep = np.flatnonzero(reason_of == "")
    removed = {
        reason: np.flatnonzero(reason_of == reason)
        for reason in dict.fromkeys(r for r in reasons if r is not None)
    }
    info = dataclasses.replace(
        slide,
        n_tiles=len(keep),
        filtered={reason: len(rows) for reason, rows in removed.items()},
    )
    kept = Bag.for_slide(
        info,
        bag.coords_slide[keep],
        tile_size_um=bag.tile_size_um,
        tile_size_px=bag.tile_size_px,
    )
    return kept, removed


def grow_pen(
    reasons: list[str | None],
    weak: list[frozenset[str]],
    coords_um: np.ndarray,
    tile_size_um: float,
) -> list[str | None]:
    """`reasons` with the pale parts of strokes added. A tile with no reason (or
    low tissue) joins the pen kind K of a neighbouring (8-neighbourhood) tile that
    has reason K when K is in its `weak` set, and then pulls in its own neighbours
    in turn."""
    out = list(reasons)
    tree = cKDTree(coords_um)
    neighbours = tree.query_ball_point(coords_um, r=tile_size_um * 1.5, p=np.inf)
    frontier = [i for i, r in enumerate(out) if r in PEN_KINDS]
    while frontier:
        next_frontier: list[int] = []
        for i in frontier:
            kind = out[i]
            for j in neighbours[i]:
                if out[j] in PEN_KINDS or kind not in weak[j]:
                    continue
                out[j] = kind
                next_frontier.append(j)
        frontier = next_frontier
    return out


def grow_shifted(
    reasons: list[str | None],
    shifted: np.ndarray,
    coords_um: np.ndarray,
    tile_size_um: float,
    *,
    rings: int,
) -> list[str | None]:
    """`reasons` with blue-shifted tiles (ink over tissue) added, but only up to
    `rings` tiles away from a blue pen tile: the relative colour test is looser
    than the others, so it must stay close to ink that was found."""
    out = list(reasons)
    tree = cKDTree(coords_um)
    neighbours = tree.query_ball_point(coords_um, r=tile_size_um * 1.5, p=np.inf)
    frontier = [i for i, r in enumerate(out) if r == "blue pen"]
    for _ in range(rings):
        next_frontier: list[int] = []
        for i in frontier:
            for j in neighbours[i]:
                if shifted[j] and out[j] in (None, LOW_TISSUE):
                    out[j] = "blue pen"
                    next_frontier.append(j)
        frontier = next_frontier
    return out


def _dilate_pen(
    reasons: list[str | None], coords_um: np.ndarray, *, reach_um: float
) -> list[str | None]:
    """`reasons` with PEN_DILATION for every tile that has no reason yet and lies
    within `reach_um` (a square reach, in each direction) of a tile with pen ink.
    Tiles already removed for another reason keep it."""
    pen = np.flatnonzero([r in PEN_KINDS for r in reasons])
    if len(pen) == 0:
        return reasons
    # Distances are compared with a little slack, tile positions are floats.
    near = cKDTree(coords_um[pen]).query_ball_point(
        coords_um, r=reach_um * 1.001, p=np.inf, return_length=True
    )
    return [
        PEN_DILATION if reason is None and count > 0 else reason
        for reason, count in zip(reasons, near, strict=True)
    ]


def tissue_after_masking(
    tile: Image.Image, filters: FiltersConfig, slide_ink: np.ndarray | None = None
) -> float:
    """Share of the tile's pixels that are neither glass nor masked by `pen_mask`."""
    tile = rules_copy(tile).convert("RGB")
    glass = background_mask(
        tile, filters.background_cutoff, filters.mask_hole_px, filters.mask_outer_only
    )
    ink = ink_mask(np.asarray(tile), filters.pen_mask, slide_ink)
    return float((~glass & ~ink).mean())


def classify(
    tile: Image.Image,
    filters: FiltersConfig,
    measures: dict[str, float] | None = None,
    slide_ink: np.ndarray | None = None,
) -> str | None:
    """Why `filters` remove `tile`, or None if it stays. If given, `measures` is filled
    with the measurements of `min_tissue_after_masking` and `tile_quality` (when that
    filter is on and was reached). `slide_ink`: the slide's colour ink in this tile, at
    the size of `rules_copy`."""
    tile = rules_copy(tile)
    if (
        filters.pen is not None
        and (
            kind := pen_kind(
                tile,
                filters.pen,
                blue_min_green=(
                    filters.pen_grow.blue_min_green if filters.pen_grow else None
                ),
            )
        )
        is not None
    ):
        return str(kind)
    if (
        filters.min_tissue is not None
        and tissue_fraction(tile, filters.background_cutoff) < filters.min_tissue
    ):
        return LOW_TISSUE
    if (
        filters.min_he_fraction is not None
        and he_fraction(tile) < filters.min_he_fraction
    ):
        return LOW_COLOUR
    if filters.min_tissue_after_masking is not None:
        tissue = tissue_after_masking(tile, filters, slide_ink)
        if measures is not None:
            measures["tissue"] = tissue
        if tissue < filters.min_tissue_after_masking:
            return TOO_LITTLE_TISSUE
    if filters.tile_quality is not None:
        found = measure(tile)
        if measures is not None:
            measures.update(found)
        return quality_reason(found, filters.tile_quality)
    return None


def _save_tile_table(output: Path, table: list[dict]) -> None:
    """Best effort: one row per tile (x, y, reason, measurements) for looking at the filter's decisions."""
    try:
        import csv

        columns = list(dict.fromkeys(k for row in table for k in row))
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(table)
    except Exception:
        _logger.exception(f"failed to save the tile table {output}")


def _save_overview(
    output: Path, bag: Bag, removed: dict[str, np.ndarray], settings: FilterSettings
) -> None:
    """Best effort: a thumbnail with the removed tiles outlined. Never fails the step."""
    slide = bag.slides[0]
    try:
        save_filter_overview(
            output,
            slide=slide,
            tile_size_um=bag.tile_size_um,
            removed_um={r: bag.coords_slide[rows] for r, rows in removed.items()},
            caption=f"{slide.slide_id}: {sum(len(r) for r in removed.values())} "
            f"of {len(bag)} tiles removed",
            max_dimension=settings.overview_max_dimension,
        )
    except Exception:
        _logger.exception(f"failed to save filter overview for {slide.slide_id}")
