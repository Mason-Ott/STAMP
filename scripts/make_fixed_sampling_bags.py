"""Feature folders that differ from `1_baseline` only by dropped tiles (sampling held fixed).

For every patient bag of the baseline, the tiles that the pen filter flags are found and tagged by pen kind, then
written out as new feature folders with those rows removed (no re-sampling, no refilling: ~0.5% of a bag):

  fixed_pen_all        every flagged tile dropped
  fixed_pen_black      only black-pen tiles dropped
  fixed_pen_nonblack   only blue/green/red tiles dropped
  fixed_random_all     as many RANDOM tiles dropped per patient as fixed_pen_all drops (control)

Compare each with 1_baseline on the same splits (paired): the difference is the effect of the dropped tiles only.

    python scripts/make_fixed_sampling_bags.py --root <preprocessing_tests dir>
"""
import argparse, json
from pathlib import Path

import h5py
import numpy as np

from stamp.preprocessing.slides.filters import PenRule, pen_kind
from stamp.preprocessing.slides.tile_cache import TileReader

FILTER = "256um_224px_d82e0c-fcef9f7"  # the 2_pen filter output
GRID = "256um_224px_d82e0c"
ROWS = ("coords", "coords_slide", "feats", "mask", "slide_idx", "tile_idx")


def _keys(path):
    with h5py.File(path, "r") as h:
        m = h["mask"][:].astype(bool)
        return {(int(round(x)), int(round(y))) for x, y in h["coords_slide"][:][m]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source", default="1_baseline")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    shared, rule = a.root / "shared", PenRule()
    variants = ("fixed_pen_all", "fixed_pen_black", "fixed_pen_nonblack", "fixed_random_all")
    for v in variants:
        (a.root / v / "features").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    reader, flagged_cache, stats = TileReader(), {}, []
    files = sorted((a.root / a.source / "features").glob("*.h5"))[: a.limit]
    for n, src in enumerate(files, 1):
        with h5py.File(src, "r") as h:
            slides = json.loads(h.attrs["slides"]); sidx = h["slide_idx"][:]; xy = h["coords_slide"][:]
            valid = h["mask"][:].astype(bool)
        kinds = np.full(len(xy), "", dtype=object)
        for j in np.flatnonzero(valid):
            s = slides[sidx[j]]; sid = s["slide_id"]
            if sid not in flagged_cache:
                grid_f = shared / "tile_positions" / GRID / f"{sid}.h5"
                flagged_cache[sid] = (_keys(grid_f) - _keys(shared / "filtered_positions" / FILTER / f"{sid}.h5")
                                      if grid_f.is_file() else set())
            if (int(round(xy[j, 0])), int(round(xy[j, 1]))) in flagged_cache[sid]:
                tile = reader.read(s["cache_file"], (float(xy[j, 0]), float(xy[j, 1])))
                kinds[j] = pen_kind(tile, rule) or "other"
        flagged = kinds != ""
        drop = {"fixed_pen_all": flagged, "fixed_pen_black": kinds == "black pen",
                "fixed_pen_nonblack": flagged & (kinds != "black pen")}
        rand = np.zeros(len(xy), bool)
        rand[rng.choice(np.flatnonzero(valid), int(flagged.sum()), replace=False)] = True
        drop["fixed_random_all"] = rand
        for v, d in drop.items():
            keep = valid & ~d
            with h5py.File(src, "r") as h, h5py.File(a.root / v / "features" / src.name, "w") as out:
                for k in ROWS:
                    out[k] = h[k][:][keep] if k != "mask" else np.ones(int(keep.sum()), bool)
                for k, val in h.attrs.items():
                    out.attrs[k] = val
                out.attrs["n_valid"] = int(keep.sum())
        stats.append((src.stem, int(valid.sum()), int(flagged.sum()), int((kinds == "black pen").sum())))
        if n % 20 == 0: print(f"[{n}/{len(files)}]", flush=True)
    tot = np.array([s[1:] for s in stats])
    print("tiles", tot[:, 0].sum(), "flagged", tot[:, 1].sum(), "black", tot[:, 2].sum(), "nonblack", tot[:, 1].sum() - tot[:, 2].sum())


if __name__ == "__main__":
    main()
