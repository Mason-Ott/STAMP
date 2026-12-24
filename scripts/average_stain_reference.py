"""One Macenko stain target from many slides: the median of the slides' own stains.

    # 1. each slide's stain, as the pipeline estimates it (resumable)
    python scripts/average_stain_reference.py estimate --config cfg.yaml \\
        --slides dataset.csv --out-dir stain_average/ --workers 6
    # 2. the target, from the table alone (no slide is read)
    python scripts/average_stain_reference.py combine --out-dir stain_average/ \\
        --weight groups

`estimate` fits every slide exactly as `stain.scope: slide` does in a run
(`steps/extract._fit_slide_stain`: the same tiles, glass and ink left out), with the
config's settings except `rbc: include`, so red blood cells count as tissue. It reads the
config's tile caches and never writes them: a slide without a cache fails. One row per
slide goes to `<out-dir>/slide_stains.csv` as soon as it is done, so a stopped run goes on
where it stopped; slides that failed are listed in `<out-dir>/failed.csv` and tried again
the next time. `<out-dir>/settings.json` holds the settings, and a later run with other
settings is refused, so the table never mixes two kinds of estimate.

`combine` takes the median of every value over the slides (`--weight groups`: each
group, the letters before the number in the slide name, counts as much as any other),
scales each stain vector back to length 1, and writes it as a saved stain reference
(`Macenko.save`, `exact: true`) to `src/stamp/preprocessing/stain_references/`. Use it
with `pipeline.stain.reference: <that file>`. The file name holds the number of slides,
and an existing file with other numbers is never overwritten: the reference's path is
part of a run's identity, so one name must always mean the same target.
"""

import argparse
import csv
import json
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

STAIN_COLUMNS = ["h_r", "h_g", "h_b", "e_r", "e_g", "e_b", "max_h", "max_e"]
COLUMNS = ["slide_id", "group", *STAIN_COLUMNS, "n_tiles", "n_tissue_pixels", "seconds"]


def group_of(slide_id: str) -> str:
    """The letters before the number: LNM_A0114 -> A."""
    match = re.match(r"(?:LNM_)?([A-Za-z]+)\d", slide_id)
    return match.group(1) if match else "?"


# --- estimate ------------------------------------------------------------------------


def load_config(path: Path):
    """The run's preprocessing and pipeline config, with `rbc: include`."""
    from stamp.preprocessing.config import PreprocessingConfig
    from stamp.preprocessing.pipeline.config import PipelineConfig

    config = yaml.safe_load(path.read_text())
    stain = config["pipeline"].get("stain") or {}
    if stain.get("method") != "macenko" or stain.get("scope") != "slide":
        raise SystemExit("the config needs stain: {method: macenko, scope: slide}")
    stain["rbc"] = "include"
    # only mean something for red blood cells left out
    stain.pop("rbc_min_px", None)
    stain.pop("rbc_fill_px", None)
    return PreprocessingConfig(**config["preprocessing"]), PipelineConfig(**config["pipeline"])


def estimate_settings(pre, cfg) -> dict:
    """What decides a slide's estimate, to keep with the table."""
    stain, filters = cfg.stain, cfg.filters
    return {
        "cache_dir": str(pre.cache_dir),
        "tile_size_um": pre.tile_size_um,
        "tile_size_px": pre.tile_size_px,
        "brightness_cutoff": pre.brightness_cutoff,
        "canny_cutoff": pre.canny_cutoff,
        "slide_tiles": stain.slide_tiles,
        "rbc": "include",
        "background_cutoff": filters.background_cutoff,
        "mask_hole_px": filters.mask_hole_px,
        "pen_mask": None if filters.pen_mask is None else filters.pen_mask.model_dump(mode="json"),
    }


_WORKER: dict = {}


def _start_worker(config: Path) -> None:
    import cv2
    import torch

    from stamp.preprocessing.pipeline.plan import extraction_settings
    from stamp.preprocessing.steps.extract import _normaliser

    torch.set_num_threads(1)  # the processes share the work
    cv2.setNumThreads(1)
    pre, cfg = load_config(config)
    settings = extraction_settings(pre, cfg)
    _WORKER.update(pre=pre, settings=settings, reference=_normaliser(settings))


def cache_file_of(slide_path: Path, pre) -> Path:
    """The slide's tile cache for the config's tiling, as the pipeline finds it."""
    from stamp.preprocessing.slides.tile_cache import cache_file_for

    return cache_file_for(
        slide_path,
        cache_dir=pre.cache_dir or pre.output_dir / "tile_cache",
        cache_tiles_ext=pre.cache_tiles_ext,
        tile_size_um=pre.tile_size_um,
        tile_size_px=pre.tile_size_px,
        brightness_cutoff=pre.brightness_cutoff,
        canny_cutoff=pre.canny_cutoff,
    )


def estimate_slide(slide_path: Path) -> dict:
    """One row of the table: the slide's stain as `stain.scope: slide` finds it."""
    from stamp.preprocessing.slides.pen_mask import slide_pen_mask
    from stamp.preprocessing.slides.tile_cache import read_tile_positions
    from stamp.preprocessing.steps.extract import _fit_slide_stain

    started = time.perf_counter()
    pre, settings = _WORKER["pre"], _WORKER["settings"]
    cache = cache_file_of(slide_path, pre)
    if not cache.is_file():
        raise FileNotFoundError(f"no tile cache {cache.name} (this script never tiles)")
    rule = settings.pen_mask
    ink = (
        slide_pen_mask(str(cache), pre.tile_size_um, rule)
        if rule is not None and rule.colour
        else None
    )
    fit = _fit_slide_stain(
        str(cache), settings, _WORKER["reference"], None, ink, pre.tile_size_px
    )
    vectors = fit.stain_vectors.double().numpy()  # 3 x 2: haematoxylin, eosin
    values = [*vectors[:, 0], *vectors[:, 1], *fit.max_concentration.double().numpy()]
    return {
        "slide_id": slide_path.stem,
        "group": group_of(slide_path.stem),
        **{k: f"{v:.6f}" for k, v in zip(STAIN_COLUMNS, values)},
        "n_tiles": min(settings.stain_slide_tiles, len(read_tile_positions(cache))),
        "n_tissue_pixels": fit.n_tissue_pixels,
        "seconds": f"{time.perf_counter() - started:.1f}",
    }


def _safe_estimate(slide_path: Path) -> tuple[dict | None, str | None]:
    try:
        return estimate_slide(slide_path), None
    except Exception as error:  # one bad slide shouldn't stop the others
        return None, f"{type(error).__name__}: {error}"


def slide_ids(source: str) -> list[str]:
    """Slide names from a table with a slide_id column, a text file, or one name."""
    path = Path(source)
    if path.suffix == ".csv":
        with path.open() as file:
            rows = list(csv.DictReader(file))
        column = next(c for c in ("slide_id", "StudyID/SlideID") if c in rows[0])
        names = [r[column].strip() for r in rows]
    elif path.is_file():
        names = [line.strip() for line in path.read_text().splitlines()]
    else:
        names = [source]
    return list(dict.fromkeys(n for n in names if n))


def read_table(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as file:
        return list(csv.DictReader(file))


def estimate(args) -> None:
    from stamp.preprocessing import supported_extensions

    pre, cfg = load_config(args.config)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    settings = estimate_settings(pre, cfg)
    saved = out / "settings.json"
    if saved.is_file() and json.loads(saved.read_text()) != settings:
        raise SystemExit(
            f"{out} holds estimates made with other settings (see {saved}): use a new --out-dir"
        )
    saved.write_text(json.dumps(settings, indent=1) + "\n")

    wanted = [name for source in args.slides for name in slide_ids(source)]
    if args.sample:
        wanted = sorted(random.Random(args.seed).sample(wanted, min(args.sample, len(wanted))))
    found = {
        p.stem: p for p in pre.wsi_dir.glob("*") if p.suffix.lower() in supported_extensions
    }
    table = out / "slide_stains.csv"
    done = {row["slide_id"] for row in read_table(table)}
    missing = [n for n in wanted if n not in found]
    todo = [found[n] for n in wanted if n in found and n not in done]
    print(
        f"{len(wanted)} slides: {len(wanted) - len(todo) - len(missing)} done before, "
        f"{len(todo)} to do, {len(missing)} not in {pre.wsi_dir}",
        flush=True,
    )

    failed = {n: f"not found in {pre.wsi_dir}" for n in missing}
    started = time.perf_counter()
    new_file = not table.is_file()
    with table.open("a", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        if new_file:
            writer.writeheader()
        with ProcessPoolExecutor(
            args.workers, initializer=_start_worker, initargs=(args.config,)
        ) as pool:
            jobs = {pool.submit(_safe_estimate, path): path for path in todo}
            for i, job in enumerate(as_completed(jobs), 1):
                row, error = job.result()
                name = jobs[job].stem
                if row is None:
                    failed[name] = error
                    print(f"{name}: failed: {error}", flush=True)
                else:
                    writer.writerow(row)
                    file.flush()
                elapsed = time.perf_counter() - started
                print(
                    f"[{i}/{len(todo)}] {name} {'' if row else 'FAILED '}"
                    f"({elapsed / i * (len(todo) - i) / 60:.0f} min left)",
                    flush=True,
                )
    with (out / "failed.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["slide_id", "error"])
        writer.writerows(sorted(failed.items()))
    print(f"{len(failed)} slides failed (see {out / 'failed.csv'})")


# --- combine -------------------------------------------------------------------------


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The value at which half the weight lies on either side (the mean of the two
    middle values when the halves split exactly between them)."""
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    below = np.cumsum(weights) / weights.sum()
    i = int(np.searchsorted(below, 0.5))
    if np.isclose(below[i], 0.5) and i + 1 < len(values):
        return float((values[i] + values[i + 1]) / 2)
    return float(values[i])


def weights_for(groups: list[str], weight: str) -> np.ndarray:
    """slides: every slide counts the same. groups: every group counts the same, its
    slides sharing its weight."""
    if weight == "slides":
        return np.ones(len(groups))
    sizes = {g: groups.count(g) for g in set(groups)}
    return np.array([1 / sizes[g] for g in groups])


def combine_stains(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`values`: one row per slide in STAIN_COLUMNS order. The median target: 3 x 2
    stain vectors (each of length 1) and the 2 maximum concentrations."""
    median = np.array([weighted_median(column, weights) for column in values.T])
    vectors = median[:6].reshape(2, 3).T
    vectors /= np.linalg.norm(vectors, axis=0)
    return vectors, median[6:]


def angles_to(values: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Per slide, the angle in degrees of its haematoxylin and eosin to the target's."""
    out = []
    for k in range(2):
        own = values[:, 3 * k : 3 * k + 3]
        cos = own @ vectors[:, k] / np.linalg.norm(own, axis=1)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.stack(out, axis=1)


def reference_path(folder: Path, name: str | None, n_slides: int, weight: str) -> Path:
    default = f"stain_reference_median{n_slides}" + ("_groups" if weight == "groups" else "")
    return folder / f"{name or default}.json"


def combine(args) -> None:
    from stamp.preprocessing.stain import Macenko

    rows = read_table(args.out_dir / "slide_stains.csv")
    if args.slides:
        keep = {n for source in args.slides for n in slide_ids(source)}
        rows = [r for r in rows if r["slide_id"] in keep]
    if not rows:
        raise SystemExit("no slide estimates to combine")
    values = np.array([[float(r[c]) for c in STAIN_COLUMNS] for r in rows])
    groups = [r["group"] for r in rows]
    vectors, max_concentration = combine_stains(values, weights_for(groups, args.weight))

    path = reference_path(args.reference_dir, args.name, len(rows), args.weight)
    how = "each group of slides weighted equally" if args.weight == "groups" else "each slide weighted equally"
    source = (
        f"median of the slide-level Macenko stains (rbc: include) of {len(rows)} slides, "
        f"{how}; each stain vector scaled to length 1"
    )
    target = Macenko.from_values(vectors.tolist(), max_concentration.tolist())
    if path.is_file():
        old = Macenko.load(path)._normalizer
        if not (
            np.allclose(old.HERef.numpy(), vectors, atol=1e-6)
            and np.allclose(old.maxCRef.numpy(), max_concentration, atol=1e-6)
        ):
            raise SystemExit(
                f"{path} exists with other numbers; a reference name must always mean one "
                "target, so give another --name"
            )
    target.save(path, source=source, exact=True)

    angles = angles_to(values, vectors)
    summary = {
        "reference": str(path),
        "n_slides": len(rows),
        "weight": args.weight,
        "groups": {g: groups.count(g) for g in sorted(set(groups))},
        "target": {
            "haematoxylin": vectors[:, 0].round(4).tolist(),
            "eosin": vectors[:, 1].round(4).tolist(),
            "max_concentration": max_concentration.round(4).tolist(),
        },
        "per_group": {},
        "furthest_slides": [
            {"slide_id": rows[i]["slide_id"], "h_deg": round(float(angles[i, 0]), 1), "e_deg": round(float(angles[i, 1]), 1)}
            for i in np.argsort(-angles.max(1))[:15]
        ],
    }
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        v, m = combine_stains(values[idx], np.ones(len(idx)))
        summary["per_group"][g] = {
            "n": len(idx),
            "haematoxylin": v[:, 0].round(4).tolist(),
            "eosin": v[:, 1].round(4).tolist(),
            "max_concentration": m.round(4).tolist(),
            "median_angle_to_target_deg": np.median(angles[idx], axis=0).round(2).tolist(),
        }
    (args.out_dir / f"{path.stem}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("estimate", help="each slide's stain, into a table")
    one.add_argument("--config", type=Path, required=True)
    one.add_argument("--slides", nargs="+", required=True, help="a table with slide_id, a text file, or names")
    one.add_argument("--out-dir", type=Path, required=True)
    one.add_argument("--workers", type=int, default=4)
    one.add_argument("--sample", type=int, help="only this many slides, chosen at random")
    one.add_argument("--seed", type=int, default=0)
    two = commands.add_parser("combine", help="the target, from the table")
    two.add_argument("--out-dir", type=Path, required=True)
    two.add_argument("--slides", nargs="+", help="only these slides of the table")
    two.add_argument("--weight", choices=["slides", "groups"], default="slides")
    two.add_argument("--name", help="file name without .json (default: from the slide count)")
    two.add_argument("--reference-dir", type=Path, help="default: the package's stain_references/")
    args = parser.parse_args()
    if args.command == "combine" and args.reference_dir is None:
        from stamp.preprocessing.stain import SAVED_REFERENCES

        args.reference_dir = SAVED_REFERENCES
    (estimate if args.command == "estimate" else combine)(args)


if __name__ == "__main__":
    main()
