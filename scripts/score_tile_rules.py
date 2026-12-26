"""Score the tile rules against the corrections made in QuPath's Tile review tab.

    python scripts/score_tile_rules.py                       # reviews in ~/tile-reviews
    python scripts/score_tile_rules.py --reviews new/ --corrections ~/tile-reviews/corrections

A correction says what should be *marked* on a tile. Whether the tile should be kept follows
from how much tissue those marks leave, compared with `min_tissue_after_masking`. So the
same corrections can score other rules: export the slides with another config
(`export_tile_review.py --out-dir new/`) and use the second form.

Only tiles that were kept or had too little tissue are judged. Tiles dropped for another
reason, such as blur or background, are left to the rules.

Rates come only from the random check. Its tiles are a fixed number per result and slide,
so every tile is weighted by how many tiles it stands for. Tiles corrected while browsing
are listed too, but they were picked for looking wrong, so no rate can be based on them.

Writes report.txt and labels.csv (every checked tile with the tile's measurements) to
`<reviews>/scores/`.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from stamp.preprocessing.slides.review_marks import (
    BLOOD,
    NOT_TISSUE,
    OTHER,
    gathered,
    not_tissue,
)

INK, RBC, GLASS = 1, 2, 4  # bits in the review's masks
CORRECTIONS_FORMAT = 1
KEPT, TOO_LITTLE = "kept", "too little tissue"


def wilson(share: float, n: float) -> tuple[float, float]:
    """95% interval of a share seen in n tiles."""
    z = 1.96
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(rows: list[dict], wrong) -> tuple[float, float, float]:
    """Weighted share of rows for which `wrong(row)`, with its 95% interval."""
    weights = np.array([r["weight"] for r in rows])
    share = float(sum(r["weight"] for r in rows if wrong(r)) / weights.sum())
    # Unequal weights make the sample worth fewer tiles (Kish's effective size)
    effective = float(weights.sum() ** 2 / (weights**2).sum())
    return share, *wilson(share, effective)


def read_slide(folder: Path, reviews: Path, notes: list[str]) -> tuple[list, list, int]:
    """The checked tiles of one slide, their marks' pixel counts, and how many tiles of the
    random check still have to be checked."""
    corrections = json.loads((folder / "corrections.json").read_text())
    if corrections["format"] != CORRECTIONS_FORMAT:
        notes.append(f"{folder.name}: skipped, unknown format {corrections['format']}")
        return [], [], 0
    review = reviews / folder.name
    if not (review / "manifest.json").exists():
        notes.append(f"{folder.name}: skipped, it has no review in {reviews}")
        return [], [], 0
    manifest = json.loads((review / "manifest.json").read_text())
    if any(manifest[k] != corrections[k] for k in ("width", "height", "tile_px")):
        notes.append(
            f"{folder.name}: skipped, its review has another size or tile grid"
        )
        return [], [], 0
    with (review / "tiles.csv").open() as file:
        tiles = {(int(r["col"]), int(r["row"])): r for r in csv.DictReader(file)}

    marked = {
        tuple(int(v) for v in path.stem.split("_")): path
        for path in sorted(folder.glob("*_*.png"))
    }
    old = sum((t["col"], t["row"]) not in marked for t in corrections["tiles"])
    if old:
        notes.append(
            f"{folder.name}: {old} old keep/drop answers without marks are not used"
        )
    least = manifest["filters"].get("min_tissue_after_masking")
    if least is None:
        notes.append(
            f"{folder.name}: no min_tissue_after_masking, so only its marks are scored"
        )
    sample = {(t["col"], t["row"]): t for t in corrections["sample"]}
    # A stratum is a result at the time the sample was drawn. With only some of its tiles
    # checked (they come in random order), those stand for all of it.
    checked = Counter(s["stratum"] for key, s in sample.items() if key in marked)
    rows = []
    masks = []
    with ZipFile(review / "masks.zip") as file:
        names = set(file.namelist())
        bits = INK | (GLASS if manifest["filters"].get("mask_background") else 0)

        def by_rules(name: str) -> tuple[np.ndarray, np.ndarray]:
            """The rules' marks of a tile, and where its glass is."""
            with file.open(name) as stream:
                found = np.asarray(Image.open(stream))
            marks = np.where((found & bits) > 0, OTHER, np.where(found & RBC, BLOOD, 0))
            return marks, (found & GLASS) > 0

        for key, path in marked.items():
            if path.name not in names:
                notes.append(f"{folder.name} {path.stem}: marks skipped, no image")
                continue
            truth, (found, glass) = np.asarray(Image.open(path)), by_rules(path.name)
            if truth.shape != found.shape:
                notes.append(f"{folder.name} {path.stem}: marks skipped, other size")
                continue
            areas = {
                "masked": (not_tissue(truth), found == OTHER),
                "blood": (truth == BLOOD, found == BLOOD),
            }
            tile_masks = {
                kind: {
                    "should": int(should.sum()),
                    "missed": int((should & ~marked_so).sum()),
                    "others": int((~should).sum()),
                    "extra": int((marked_so & ~should).sum()),
                }
                for kind, (should, marked_so) in areas.items()
            }
            # The rules don't say which kind they mask, so only what they miss of each
            for kind, value in NOT_TISSUE.items():
                tile_masks[kind] = {
                    "should": int((truth == value).sum()),
                    "missed": int(((truth == value) & (found != OTHER)).sum()),
                }
            masks.append(tile_masks)
            tile, drawn = tiles[key], sample.get(key)
            tissue = float((~glass & ~not_tissue(truth)).mean())
            judged = least is not None and tile["status"] in (KEPT, TOO_LITTLE)
            rows.append(
                {
                    "slide": folder.name,
                    "col": key[0],
                    "row": key[1],
                    "result": tile["status"],
                    "should_be": (KEPT if tissue >= least else TOO_LITTLE)
                    if judged
                    else "",
                    "random": int(drawn is not None),
                    "weight": drawn["stratum_size"] / checked[drawn["stratum"]]
                    if judged and drawn
                    else 0.0,
                    "tissue_before": round(float((~glass).mean()), 4),
                    "tissue_after": round(tissue, 4),
                    **{
                        k: v
                        for k, v in tile.items()
                        if k not in ("col", "row", "x", "y", "status")
                    },
                }
            )
        left = sum(
            key not in marked
            and tiles[key]["status"] in (KEPT, TOO_LITTLE)
            and f"{key[0]}_{key[1]}.png" in names
            for key in sample
        )
    return rows, masks, left


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def report(
    rows: list[dict], masks: list[dict], unchecked: int, notes: list[str]
) -> str:
    kept = lambda r: r["result"] == KEPT  # noqa: E731
    wrong = lambda r: r["result"] != r["should_be"]  # noqa: E731
    lines = []
    judged = [r for r in rows if r["should_be"]]
    sure = [r for r in judged if r["random"]]
    lines.append(
        f"RANDOM CHECK: {len(sure)} tiles checked on {len({r['slide'] for r in sure})} "
        f"slides, {unchecked} still to do"
    )
    if sure and unchecked:
        lines.append("Finish it before relying on the rates.")
    if sure:
        lines += [
            "",
            f"{'Result':<24}{'checked':>8}{'wrong':>7}{'share wrong':>13}   95% range",
        ]
        by_result = defaultdict(list)
        for row in sure:
            by_result[row["result"]].append(row)
        for result, group in sorted(by_result.items(), key=lambda g: g[0] != KEPT):
            share, low, high = rate(group, wrong)
            lines.append(
                f"{result:<24}{len(group):>8}{sum(map(wrong, group)):>7}"
                f"{percent(share):>13}   {percent(low)} to {percent(high)}"
            )
        lines.append("")
        for text, group in (
            (
                "Tiles with enough tissue that the rules drop",
                [r for r in sure if r["should_be"] == KEPT],
            ),
            (
                "Tiles with too little tissue among those kept",
                [r for r in sure if kept(r)],
            ),
        ):
            if group:
                share, low, high = rate(group, wrong)
                lines.append(
                    f"{text}: {percent(share)} ({percent(low)} to {percent(high)}, "
                    f"{len(group)} tiles)"
                )
        lines += [
            "The ranges treat tiles as independent. Tiles of one slide are alike, so with",
            "few slides the truth can lie further out.",
        ]
    mistakes = Counter((r["result"], r["should_be"]) for r in judged if wrong(r))
    lines += ["", "ALL MISTAKES FOUND (random check and browsing)"]
    for (result, should_be), n in mistakes.most_common():
        lines.append(f"{n:>5}  {result}, should be {should_be}")
    if not mistakes:
        lines.append("    none")
    if len(judged) < len(rows):
        lines.append(f"{len(rows) - len(judged):>5}  not judged, only their marks are")
    lines += ["", f"MARKS: {len(masks)} tiles with marks you drew or confirmed"]
    for kind, name in (("masked", "Not tissue"), ("blood", "Blood")):
        total = Counter()
        for tile in masks:
            total.update(tile[kind])
        if total["should"]:
            lines.append(
                f"{name}: the rules miss {percent(total['missed'] / total['should'])} of it"
            )
        if total["others"]:
            lines.append(
                f"{name}: the rules wrongly mark {percent(total['extra'] / total['others'])} of the rest"
            )
        if kind == "masked":
            painted = {
                k: sum((Counter(t[k]) for t in masks), Counter()) for k in NOT_TISSUE
            }
            if any(painted[k]["should"] for k in NOT_TISSUE if k != "other"):
                for sort, total in painted.items():
                    if total["should"]:
                        lines.append(
                            f"  of it {sort}: the rules miss {percent(total['missed'] / total['should'])}"
                        )
    if masks:
        lines.append("You chose these tiles, so these aren't the rates over all tiles.")
    if notes:
        lines += ["", "NOTES", *notes]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reviews", type=Path, default=Path.home() / "tile-reviews")
    parser.add_argument(
        "--corrections", type=Path, help="default: the marks in <reviews>"
    )
    args = parser.parse_args()
    rows, masks, notes, unchecked = [], [], [], 0
    with gathered(args.reviews, args.corrections) as (reviews, corrections):
        for file in sorted(corrections.glob("*/corrections.json")):
            slide_rows, slide_masks, left = read_slide(file.parent, reviews, notes)
            rows += slide_rows
            masks += slide_masks
            unchecked += left
    if not rows and not masks and not notes:
        raise SystemExit(f"No corrections in {args.corrections or args.reviews} yet")
    text = report(rows, masks, unchecked, notes)
    out = args.reviews / "scores"
    out.mkdir(exist_ok=True)
    (out / "report.txt").write_text(text + "\n")
    if rows:
        with (out / "labels.csv").open("w", newline="") as file:
            columns = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(file, columns)
            writer.writeheader()
            writer.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
