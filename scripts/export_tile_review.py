"""Write what preprocessing did to every tile of a slide, for the QuPath tile-review extension.

    python scripts/export_tile_review.py --config cfg.yaml --out-dir review/ LNM_A0114 LNM_C0035
    python scripts/export_tile_review.py --config cfg.yaml --out-dir review/ --all

QuPath runs this by itself for a slide without a review, so running it by hand is only
needed to prepare many slides at once.

Uses the config's tiling, `filters` and `stain` settings and the pipeline's own code for
each decision, so it shows what a run with that config does (before sampling). No GPU or
feature extractor is needed, and nothing in the run folders is touched.

A config from another machine works too: without its cache folder, tiles are cached in
`<out-dir>/.tile_cache`. Without its stain reference (see --stain-reference) the tiles are
not normalised, and the manifest says so under `warnings`.

Per slide, in `<out-dir>/<slide file name without extension>/`:
  manifest.json  slide size, tile size, tiles per status, the settings used
  tiles.csv      one row per tile of the whole grid (columns below)
  final.zip      <col>_<row>.jpg: the tile as the model gets it (masked, normalised)
  masks.zip      <col>_<row>.png: 8-bit, 1 = ink, 2 = red blood cells, 4 = glass (added up),
                 at most 224 px, the size the rules look at (see slides/rules_size.py)
  overview.png   the final tiles as one small picture (white where there is none)

tiles.csv: col, row, x, y (top-left, full-resolution px), status, then for tiles with an
image: ink, rbc, glass, white (shares of the tile; white is after masking), normalised (0/1),
colour_change (mean absolute RGB change outside the masks), and the filters' measurements.
To try other thresholds in QuPath: tissue_<c> is the share of tissue left after masking if
pixels of at least grey value c count as glass (the manifest's `cutoffs`), and otherwise is
why the tile would be dropped if it had enough tissue: 0 = it would be kept, 1 = the first
of the manifest's `otherwise`, and so on. The manifest's `recolour` is the 3 x 3 matrix that
normalises the slide's optical densities, or null.
status: `kept`, `background: bright`, `background: no texture`, `edge of slide`, the
filter's reason (e.g. `too little tissue`, `blurred`), or `white after masking`.
"""

import argparse
import csv
import io
import json
import math
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import openslide
import torch
import yaml
from PIL import Image

from stamp.preprocessing import tiling
from stamp.preprocessing.config import PreprocessingConfig
from stamp.preprocessing.data.bags import Bag, SlideInfo
from stamp.preprocessing.data.files import ensure_dir
from stamp.preprocessing.pipeline.config import PipelineConfig
from stamp.preprocessing.pipeline.plan import extraction_settings
from stamp.preprocessing.slides.filters import background_mask, rbc_pixels
from stamp.preprocessing.slides.geometry import raster_order, tiles_inside_slide
from stamp.preprocessing.slides.pen_mask import ink_mask, slide_pen_mask
from stamp.preprocessing.slides.rules_size import enlarge, rules_copy, rules_px
from stamp.preprocessing.slides.tile_cache import (
    MAX_SUPERTILE_SIZE_SLIDE_PX,
    TileReader,
    read_tile_positions,
)
from stamp.preprocessing.slides.tile_quality import (
    measure,
    white_share,
)
from stamp.preprocessing.slides.tile_quality import reason as quality_reason
from stamp.preprocessing.slides.wsi import read_wsi_metadata
from stamp.preprocessing.stain import find_reference
from stamp.preprocessing.steps import extract, filtering, tile

FORMAT_VERSION = 1
INK, RBC, GLASS = 1, 2, 4
KEPT, BRIGHT, NO_TEXTURE, EDGE, WHITE = (
    "kept",
    "background: bright",
    "background: no texture",
    "edge of slide",
    "white after masking",
)
CUTOFFS = range(180, 251, 5)
"""Grey values from which a pixel is glass, to try in QuPath besides the config's."""
OVERVIEW_PX = 32
"""Pixels per tile of overview.png."""

_job: dict = {}
"""What the worker processes need for the current slide (inherited by forking)."""


def _tissue_by_cutoff(raw: Image.Image, ink: np.ndarray) -> dict[str, float]:
    """`tissue_after_masking` at every cutoff, finding the ink only once."""
    settings = _job["settings"]
    return {
        f"tissue_{cutoff}": float(
            (
                ~ink
                & ~background_mask(
                    raw, cutoff, settings.mask_hole_px, settings.mask_outer_only
                )
            ).mean()
        )
        for cutoff in _job["cutoffs"]
    }


def _render(position: tuple[float, float]) -> tuple[dict, bytes, bytes, np.ndarray]:
    """One tile: its measurements, the final image, the mask, and a small copy."""
    settings, cache, size = _job["settings"], _job["cache"], _job["size"]
    if "reader" not in _job:
        _job["reader"] = TileReader()
    raw = _job["reader"].read(cache, position).convert("RGB")
    # The rules see at most RULES_PX; only the final tile has the model's size
    small = rules_copy(raw)
    rgb = np.asarray(small)

    colour_ink = None
    if _job["slide_ink"] is not None:
        colour_ink = _job["slide_ink"].for_tile(position, rules_px(size))
    ink = ink_mask(rgb, settings.pen_mask, colour_ink)
    glass = background_mask(
        small, settings.background_cutoff, settings.mask_hole_px, settings.mask_outer_only
    )
    rbc = rbc_pixels(rgb, settings.rbc_min_px, settings.rbc_fill_px) & ~ink
    final, normalised = extract.prepare_tile(raw, _job["stain"], settings, colour_ink)

    out = np.asarray(final)
    seen = ~ink & ~(glass if settings.mask_background else np.zeros_like(glass))
    change = np.abs(out.astype(np.int16) - np.asarray(raw))[enlarge(seen, raw.size)]
    mask = (ink * INK + rbc * RBC + glass * GLASS).astype(np.uint8)
    jpg, png = io.BytesIO(), io.BytesIO()
    final.save(jpg, "JPEG", quality=90)
    Image.fromarray(mask).save(png, "PNG", compress_level=3)
    row = {
        "ink": ink.mean(),
        "rbc": rbc.mean(),
        "glass": glass.mean(),
        "white": white_share(final),
        "normalised": int(normalised and _job["stain"] is not None),
        "colour_change": change.mean() if change.size else 0.0,
    }
    row |= _tissue_by_cutoff(small, ink)
    reason = None
    if _job["quality"] is not None:
        reason = quality_reason(measure(small), _job["quality"])
    if (
        reason is None
        and settings.max_white is not None
        and row["white"] >= settings.max_white
    ):
        reason = WHITE
    row["otherwise"] = reason
    thumbnail = np.asarray(final.resize((OVERVIEW_PX, OVERVIEW_PX), Image.BOX))
    return row, jpg.getvalue(), png.getvalue(), thumbnail


def export(
    slide_path: Path,
    pre: PreprocessingConfig,
    cfg: PipelineConfig,
    out_dir: Path,
    workers: int,
    *,
    tag: str = "",
    warnings: list[str] | None = None,
) -> None:
    started = time.perf_counter()
    settings = extraction_settings(pre, cfg)
    wsi = read_wsi_metadata(slide_path, default_mpp=pre.default_slide_mpp)
    print("Finding tiles", flush=True)
    cache = tile.ensure_tile_cache(
        slide_path,
        tile.TilingSettings.from_config(
            pre,
            cache_dir=pre.cache_dir or pre.output_dir / "tile_cache",
            drop_edge_tiles=cfg.drop_edge_tiles,
            overview_dir=out_dir,
        ),
    )
    # The tiler's own grid (see tiling._supertiles)
    tile_px = math.ceil(pre.tile_size_um / wsi.mpp)
    per_side = max(int(MAX_SUPERTILE_SIZE_SLIDE_PX * wsi.mpp // pre.tile_size_um), 1)
    n_cols, n_rows = (
        math.ceil(wsi.width_px / tile_px),
        math.ceil(wsi.height_px / tile_px),
    )

    def cell(position) -> tuple[int, int]:
        return tuple(round(float(v) / wsi.mpp / tile_px) for v in position)

    status = {(c, r): BRIGHT for r in range(n_rows) for c in range(n_cols)}
    slide = openslide.open_slide(slide_path)
    try:
        for corner in tiling._foreground_coords(
            slide, tile_px * per_side, pre.brightness_cutoff, tiles_per_side=per_side
        ):
            col, row = corner.x // tile_px, corner.y // tile_px
            for key in (
                (col + i, row + j) for i in range(per_side) for j in range(per_side)
            ):
                if key in status:
                    status[key] = NO_TEXTURE
    finally:
        slide.close()

    positions = read_tile_positions(cache)
    positions = positions[raster_order(positions)]
    positions = positions[[cell(p) in status for p in positions]]
    inside = (
        tiles_inside_slide(positions, tile_size_um=pre.tile_size_um, wsi=wsi)
        if cfg.drop_edge_tiles
        else np.ones(len(positions), bool)
    )
    for position in positions[~inside]:
        status[cell(position)] = EDGE
    info = SlideInfo(
        slide_id=slide_path.stem,
        slide_path=str(slide_path),
        mpp=wsi.mpp,
        width_px=wsi.width_px,
        height_px=wsi.height_px,
        cache_file=str(cache),
        n_tiles=int(inside.sum()),
    )
    bag = Bag.for_slide(
        info,
        positions[inside],
        tile_size_um=pre.tile_size_um,
        tile_size_px=pre.tile_size_px,
    )
    table: list[dict] = []
    if cfg.filters.enabled and len(bag):
        filtering.filter_bag(bag, cfg.filters, table)
    measured = {}
    for position in positions[inside]:
        status[cell(position)] = KEPT
    for row in table:
        key = cell((row.pop("x"), row.pop("y")))
        status[key] = row.pop("reason") or KEPT
        measured[key] = row

    todo = [(float(x), float(y)) for x, y in positions]
    images: dict[tuple[int, int], tuple] = {}
    size = int(pre.tile_size_px)
    cutoffs = sorted({*CUTOFFS, settings.background_cutoff})
    recolour = None
    if todo:
        print("Finding ink and stains", flush=True)
        locations = [(str(cache), todo[0])]
        slide_ink = (
            slide_pen_mask(cache, pre.tile_size_um, settings.pen_mask)
            if settings.pen_mask is not None
            else None
        )
        stain = extract._slide_stains(
            locations, settings, {str(cache): slide_ink}, size
        ).get(str(cache), extract._normaliser(settings))
        if hasattr(stain, "_recolour") and np.isfinite(stain._recolour).all():
            recolour = stain._recolour.tolist()
        _job.clear()
        _job.update(
            settings=settings,
            cache=str(cache),
            size=size,
            slide_ink=slide_ink,
            stain=stain,
            cutoffs=cutoffs,
            quality=cfg.filters.tile_quality,
        )
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            for position, result in zip(todo, pool.map(_render, todo, chunksize=8)):
                images[cell(position)] = result
                if len(images) % 50 == 0:
                    print(f"Processed {len(images)} of {len(todo)} tiles", flush=True)

    if settings.max_white is not None:
        for key, (row, *_) in images.items():
            if status[key] == KEPT and row["white"] >= settings.max_white:
                status[key] = WHITE

    otherwise = sorted({row["otherwise"] for row, *_ in images.values()} - {None})
    for row, *_ in images.values():
        reason = row["otherwise"]
        row["otherwise"] = 0 if reason is None else otherwise.index(reason) + 1

    # Written next to the final place and then moved, so a review is never half finished
    # and a viewer that has the old one open is not disturbed.
    folder = out_dir / f".{slide_path.stem}.{os.getpid()}"
    ensure_dir(folder)
    overview = np.full((n_rows * OVERVIEW_PX, n_cols * OVERVIEW_PX, 3), 255, np.uint8)
    with (
        ZipFile(folder / "final.zip", "w", ZIP_STORED) as finals,
        ZipFile(folder / "masks.zip", "w", ZIP_STORED) as masks,
    ):
        for (col, row), (_, jpg, png, small) in images.items():
            finals.writestr(f"{col}_{row}.jpg", jpg)
            masks.writestr(f"{col}_{row}.png", png)
            y, x = row * OVERVIEW_PX, col * OVERVIEW_PX
            overview[y : y + OVERVIEW_PX, x : x + OVERVIEW_PX] = small
    Image.fromarray(overview).save(folder / "overview.png")

    rows = [
        {
            "col": col,
            "row": row,
            "x": col * tile_px,
            "y": row * tile_px,
            "status": status[col, row],
            **{
                k: round(float(v), 4)
                for k, v in {
                    **(images[col, row][0] if (col, row) in images else {}),
                    **measured.get((col, row), {}),
                }.items()
                if math.isfinite(v)  # nan: could not be measured, so left empty
            },
        }
        for col, row in status
    ]
    with (folder / "tiles.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    counts = {s: 0 for s in dict.fromkeys(status.values())}
    for value in status.values():
        counts[value] += 1
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "format": FORMAT_VERSION,
                "slide": slide_path.name,
                "tag": tag,
                "warnings": warnings or [],
                "width": wsi.width_px,
                "height": wsi.height_px,
                "mpp": wsi.mpp,
                "tile_px": tile_px,
                "image_px": size,
                "columns": n_cols,
                "rows": n_rows,
                "counts": counts,
                "cutoffs": cutoffs,
                "otherwise": otherwise,
                "recolour": recolour,
                "filters": cfg.filters.model_dump(mode="json"),
                "stain": cfg.stain.model_dump(mode="json"),
            },
            indent=1,
        )
    )
    final = out_dir / slide_path.stem
    if final.exists():
        if not (final / "manifest.json").exists():
            shutil.rmtree(folder)
            raise FileExistsError(f"{final} exists and is not a tile review")
        shutil.rmtree(final)
    folder.rename(final)
    shown = ", ".join(f"{n} {s}" for s, n in counts.items() if s != BRIGHT)
    print(f"{slide_path.stem}: {shown} ({time.perf_counter() - started:.0f} s)")


def load_config(
    path: Path, out_dir: Path, stain_reference: Path | None
) -> tuple[PreprocessingConfig, PipelineConfig, list[str]]:
    """The run's config, adapted to this machine, and what that changes in the result."""
    config = yaml.safe_load(path.read_text())
    pre, pipeline = config["preprocessing"], config["pipeline"]
    warnings = []
    if not pre.get("cache_dir") or not Path(pre["cache_dir"]).parent.is_dir():
        pre["cache_dir"] = out_dir / ".tile_cache"
    stain = pipeline.get("stain") or {}
    if stain_reference is not None and stain.get("reference"):
        stain["reference"] = stain_reference
    reference = stain.get("reference")
    if reference:
        found = find_reference(Path(reference), allow_approximate=True)
        if found.suffix == ".json" and not json.loads(found.read_text())["exact"]:
            warnings.append(
                "Colours are close to, not exactly, those of a real run: the saved stain "
                "reference comes from a compressed copy of the image."
            )
        reference = stain["reference"] = found
    if reference and not reference.is_file():
        warnings.append(
            f"Not stain normalised: the stain reference {reference} is not on this computer."
        )
        pipeline["stain"] = {}
    return PreprocessingConfig(**pre), PipelineConfig(**pipeline), warnings


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "slides", nargs="*", help="slide names without extension, or paths"
    )
    parser.add_argument("--all", action="store_true", help="every slide in wsi_dir")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--stain-reference", type=Path, help="use this image instead of the config's"
    )
    parser.add_argument("--tag", default="", help="kept in the manifest, for QuPath")
    args = parser.parse_args()
    if bool(args.slides) == args.all:
        parser.error("give slides, or --all")

    from stamp.preprocessing import supported_extensions

    pre, cfg, warnings = load_config(args.config, args.out_dir, args.stain_reference)
    torch.set_num_threads(1)  # the processes share the work, and forking needs it
    found = {}
    if args.all or not all(Path(name).is_file() for name in args.slides):
        found = {
            p.stem: p
            for p in sorted(pre.wsi_dir.glob("**/*"))
            if p.suffix.lower() in supported_extensions
        }
    failed = []
    for name in found if args.all else args.slides:
        path = Path(name) if Path(name).is_file() else found.get(name)
        if path is None:
            print(f"{name}: not found in {pre.wsi_dir}")
            failed.append(name)
            continue
        try:
            export(
                path,
                pre,
                cfg,
                args.out_dir,
                args.workers,
                tag=args.tag,
                warnings=warnings,
            )
        except Exception as error:  # one bad slide shouldn't stop the others
            print(f"{name}: failed: {type(error).__name__}: {error}")
            failed.append(name)
    if failed:
        raise SystemExit(f"{len(failed)} slides failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
