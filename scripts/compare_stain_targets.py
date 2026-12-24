"""Compare stain normalisation settings on the same tiles of many slides.

    python scripts/compare_stain_targets.py --config cfg.yaml --out-dir cmp/ \\
        --condition raw:none \\
        --condition current:config \\
        --condition median:path/to/stain_reference.json:include \\
        --slides LNM_A0081 ... --per-group 20 --groups-from dataset.csv

Each `--condition` is `name:none` (no stain normalisation, masks only),
`name:config` (the config's stain settings) or `name:<reference>:<rbc>` (the config's
settings with another reference and `rbc`). Every tile goes through the pipeline's own
`prepare_tile` with the slide's own `SlideMacenko` fit, so it is what the model sees.

Per slide, `--tiles` random tiles with at least `--min-tissue` tissue after masking
(glass and ink) are used, the same ones for every condition. Writes to `--out-dir`:
  slides.csv  per slide and condition: mean colour of the tissue pixels (the same
              pixels in every condition: not glass on the raw tile, not masked), the
              share of them clipped (clip_low: a channel at 0, clip_high: at 255) or nearly black (all
              channels < 50), and the tiles that could not be normalised
  tiles.csv   per tile: what it shows on the raw tile (haematoxylin and eosin amount
              with the slide's own stains, red blood cell share, tissue share, mean
              optical density), to pick tiles for a contact sheet
  tiles/<slide>.npz  the tiles as the model sees them, per condition
Slide and tile caches are only read.
"""

import argparse
import csv
import dataclasses
import random
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from average_stain_reference import (  # noqa: E402
    cache_file_of,
    group_of,
    load_config as load_include_config,
    slide_ids,
)

_W: dict = {}


def _load(config: Path):
    import yaml

    from stamp.preprocessing.config import PreprocessingConfig
    from stamp.preprocessing.pipeline.config import PipelineConfig

    raw = yaml.safe_load(config.read_text())
    return PreprocessingConfig(**raw["preprocessing"]), PipelineConfig(**raw["pipeline"])


def _start(config: Path, conditions: list[str]) -> None:
    import cv2
    import torch

    from stamp.preprocessing.pipeline.plan import extraction_settings
    from stamp.preprocessing.steps.extract import _normaliser

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    pre, cfg = _load(config)
    base = extraction_settings(pre, cfg)
    _, include_cfg = load_include_config(config)  # the config with rbc: include
    parsed = {}
    for spec in conditions:
        name, how, *rest = spec.split(":")
        if how == "none":
            parsed[name] = (dataclasses.replace(base, stain_method="none"), None)
            continue
        settings = base
        if how != "config":
            settings = dataclasses.replace(
                base,
                stain_reference=Path(how),
                rbc=rest[0],
                rbc_min_px=0 if rest[0] == "include" else base.rbc_min_px,
                rbc_fill_px=0 if rest[0] == "include" else base.rbc_fill_px,
            )
        parsed[name] = (settings, _normaliser(settings))
    include_settings = dataclasses.replace(base, rbc="include", rbc_min_px=0, rbc_fill_px=0)
    _W.update(pre=pre, base=base, conditions=parsed, include=include_settings)


def _measure_slide(slide_path: Path, n_tiles: int, min_tissue: float, out_dir: Path) -> tuple[list, list]:
    from PIL import Image

    from stamp.preprocessing.slides.filters import background_mask, rbc_pixels
    from stamp.preprocessing.slides.pen_mask import ink_mask, slide_pen_mask
    from stamp.preprocessing.slides.rules_size import enlarge, rules_copy, rules_px
    from stamp.preprocessing.slides.tile_cache import TileReader, read_tile_positions
    from stamp.preprocessing.stain import _OPTICAL_DENSITY
    from stamp.preprocessing.steps.extract import _fit_slide_stain, prepare_tile

    pre, base = _W["pre"], _W["base"]
    cache = str(cache_file_of(slide_path, pre))
    rule = base.pen_mask
    ink_slide = slide_pen_mask(cache, pre.tile_size_um, rule) if rule is not None and rule.colour else None
    fits = {}
    for name, (settings, reference) in _W["conditions"].items():
        if reference is not None:
            fits[name] = _fit_slide_stain(cache, settings, reference, None, ink_slide, pre.tile_size_px)
    own = _fit_slide_stain(cache, _W["include"], next(r for _, r in _W["conditions"].values() if r is not None), None, ink_slide, pre.tile_size_px)
    to_conc = np.linalg.pinv(own.stain_vectors.double().numpy())

    positions = read_tile_positions(Path(cache))
    order = np.random.default_rng(zlib.crc32(slide_path.stem.encode())).permutation(len(positions))
    reader = TileReader()
    slide_id = slide_path.stem
    sums = {n: np.zeros(3) for n in _W["conditions"]}
    low = {n: 0 for n in _W["conditions"]}
    high = {n: 0 for n in _W["conditions"]}
    black = {n: 0 for n in _W["conditions"]}
    failed = {n: 0 for n in _W["conditions"]}
    n_pixels = 0
    tile_rows, images = [], {n: [] for n in _W["conditions"]}
    try:
        for index in order:
            if len(tile_rows) >= n_tiles:
                break
            position = (float(positions[index][0]), float(positions[index][1]))
            tile = reader.read(cache, position).convert("RGB")
            rgb = np.asarray(tile)
            small = rules_copy(tile)  # the rules judge a 224 px copy, as in the pipeline
            small_rgb = np.asarray(small)
            ink = None if ink_slide is None else ink_slide.for_tile(position, rules_px(pre.tile_size_px))
            masked = ink_mask(small_rgb, rule, ink)
            small_tissue = ~background_mask(small, base.background_cutoff, base.mask_hole_px, False) & ~masked
            tissue = enlarge(small_tissue, tile.size)
            if tissue.mean() < min_tissue:
                continue
            od = Image.fromarray(rgb)
            density = _OPTICAL_DENSITY[rgb[tissue]]
            conc = density @ to_conc.T.astype(np.float32)
            tile_rows.append({
                "slide_id": slide_id, "group": group_of(slide_id), "tile": len(tile_rows),
                "x": position[0], "y": position[1],
                "tissue": round(float(tissue.mean()), 3),
                "h": round(float(conc[:, 0].mean()), 4), "e": round(float(conc[:, 1].mean()), 4),
                "rbc": round(float((rbc_pixels(small_rgb, 15) & small_tissue).mean()), 4),
                "od": round(float(density.mean()), 4),
            })
            n_pixels += int(tissue.sum())
            for name, (settings, _) in _W["conditions"].items():
                out, ok = prepare_tile(od, fits.get(name), settings, ink)
                pixels = np.asarray(out)
                failed[name] += not ok
                t = pixels[tissue].astype(np.int32)
                sums[name] += t.sum(0)
                low[name] += int((t == 0).any(1).sum())
                high[name] += int((t == 255).any(1).sum())
                black[name] += int((t < 50).all(1).sum())
                images[name].append(pixels)
    finally:
        reader.close()
    if not tile_rows:
        raise ValueError("no tile with enough tissue")
    np.savez_compressed(out_dir / "tiles" / f"{slide_id}.npz", **{n: np.stack(v) for n, v in images.items()})
    slide_rows = []
    for name in _W["conditions"]:
        mean = sums[name] / n_pixels
        slide_rows.append({
            "slide_id": slide_id, "group": group_of(slide_id), "condition": name,
            "r": round(mean[0], 2), "g": round(mean[1], 2), "b": round(mean[2], 2),
            "clip_low": round(low[name] / n_pixels, 5), "clip_high": round(high[name] / n_pixels, 5), "black": round(black[name] / n_pixels, 5),
            "failed_tiles": failed[name], "n_tiles": len(tile_rows), "n_pixels": n_pixels,
        })
    return slide_rows, tile_rows


def _safe(*args):
    try:
        return _measure_slide(*args), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def main() -> None:
    from stamp.preprocessing import supported_extensions

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--condition", action="append", required=True)
    parser.add_argument("--slides", nargs="*", default=[], help="slides always included")
    parser.add_argument("--groups-from", help="table of slides to draw --per-group from")
    parser.add_argument("--per-group", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tiles", type=int, default=48)
    parser.add_argument("--min-tissue", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    pre, _ = _load(args.config)
    wanted = [n for s in args.slides for n in slide_ids(s)]
    if args.per_group:
        pool = [n for n in slide_ids(args.groups_from) if n not in wanted]
        rng = random.Random(args.seed)
        for g in sorted({group_of(n) for n in pool}):
            members = [n for n in pool if group_of(n) == g]
            wanted += sorted(rng.sample(members, min(args.per_group, len(members))))
    found = {p.stem: p for p in pre.wsi_dir.glob("*") if p.suffix.lower() in supported_extensions}
    (args.out_dir / "tiles").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "slides_used.txt").write_text("\n".join(wanted) + "\n")
    slide_rows, tile_rows, failed = [], [], []
    with ProcessPoolExecutor(args.workers, initializer=_start, initargs=(args.config, args.condition)) as pool:
        jobs = {pool.submit(_safe, found[n], args.tiles, args.min_tissue, args.out_dir): n for n in wanted}
        for i, job in enumerate(as_completed(jobs), 1):
            result, error = job.result()
            if result is None:
                failed.append((jobs[job], error))
                print(f"{jobs[job]}: failed: {error}", flush=True)
                continue
            slide_rows += result[0]
            tile_rows += result[1]
            print(f"[{i}/{len(wanted)}] {jobs[job]}", flush=True)
    for name, rows in (("slides.csv", slide_rows), ("tiles.csv", tile_rows)):
        rows.sort(key=lambda r: (r["slide_id"], r.get("condition", ""), r.get("tile", 0)))
        with (args.out_dir / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (args.out_dir / "failed.csv").open("w", newline="") as file:
        csv.writer(file).writerows([("slide_id", "error"), *failed])
    print(f"{len(wanted) - len(failed)} slides done, {len(failed)} failed")


if __name__ == "__main__":
    main()
