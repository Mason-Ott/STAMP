"""Propose reference tiles for stain normalisation.

    python scripts/pick_stain_reference.py /path/to/tile_cache --out-dir stain_refs/
    python scripts/pick_stain_reference.py cache/A.zip cache/B.zip --config cfg.yaml ...

Reads tiles from STAMP tile-cache zips (a folder of them, or files), keeps the ones
that pass the config's `pipeline.filters` (if `--config` is given), and drops tiles
that are not mostly tissue. Of what is left it proposes the tiles whose stain colour
is closest to the cohort's median: a typical tile, not an extreme one, so that
normalising to it moves most slides only a little.

Outputs, in `--out-dir`: `candidate_1.png` ... (best first) and `candidates.png`, a
sheet of them. Look at the sheet, pick one that is well stained, in focus and
free of pen, and give its path as `pipeline.stain.reference`.
"""

import argparse
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml
from PIL import Image

from stamp.preprocessing.pipeline.config import FiltersConfig
from stamp.preprocessing.slides.tile_cache import tile_members
from stamp.preprocessing.stain import MIN_STAINED_FRACTION  # noqa: F401  (docs)
from stamp.preprocessing.steps.filtering import classify

MIN_TISSUE = 0.9
"""Candidates must be at least this much tissue (grey value below 220)."""


def mean_od(tile: Image.Image) -> np.ndarray:
    """Mean optical density of the tile's stained pixels, per channel."""
    pixels = np.asarray(tile.convert("RGB")).reshape(-1, 3).astype(np.float32)
    density = -np.log((pixels + 1) / 240)
    stained = density[~(density < 0.15).any(axis=1)]
    return stained.mean(0) if len(stained) else np.zeros(3, np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("caches", nargs="+", type=Path, help="cache zips or folders")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="to apply its pipeline.filters")
    parser.add_argument("--per-slide", type=int, default=30, help="tiles tried per zip")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    filters = FiltersConfig(min_tissue=MIN_TISSUE)
    if args.config:
        configured = yaml.safe_load(args.config.read_text())["pipeline"].get("filters")
        filters = FiltersConfig(**(configured or {})).model_copy(
            update={"min_tissue": MIN_TISSUE}
        )

    zips = [
        p
        for path in args.caches
        for p in (sorted(path.glob("*.zip")) if path.is_dir() else [path])
    ]
    rng = random.Random(args.seed)
    tiles: list[tuple[Image.Image, str]] = []
    for zip_path in zips:
        with ZipFile(zip_path) as cache:
            members = tile_members(cache)
            names = rng.sample(list(members.values()), min(args.per_slide, len(members)))
            for name in names:
                with cache.open(name) as fp:
                    image = Image.open(fp).convert("RGB")
                    image.load()
                if classify(image, filters) is None:
                    tiles.append((image, f"{zip_path.name}:{name}"))
    if not tiles:
        raise SystemExit("no tile passed the filters")

    descriptors = np.stack([mean_od(image) for image, _ in tiles])
    distance = np.linalg.norm(descriptors - np.median(descriptors, axis=0), axis=1)
    best = np.argsort(distance)[: args.candidates]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    size = tiles[0][0].size[0]
    sheet = Image.new("RGB", (size * len(best), size))
    for rank, index in enumerate(best, start=1):
        image, source = tiles[index]
        image.save(args.out_dir / f"candidate_{rank}.png")
        sheet.paste(image, ((rank - 1) * size, 0))
        print(f"candidate_{rank}.png  {source}")
    sheet.save(args.out_dir / "candidates.png")
    print(f"{len(tiles)} usable tiles from {len(zips)} caches; see {args.out_dir}")


if __name__ == "__main__":
    main()
