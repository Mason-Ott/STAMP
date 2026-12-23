"""Score the tile rules against the corrections made in QuPath's Tile review tab.

    python scripts/score_tile_rules.py                       # reviews in ~/tile-reviews
    python scripts/score_tile_rules.py --reviews new/ --corrections ~/tile-reviews/corrections

A correction says what *should* happen to a tile, so the same corrections can score other
rules: export the slides with another config (`export_tile_review.py --out-dir new/`) and
use the second form.

Rates come only from the random check. Its tiles are a fixed number per result and slide,
so every tile is weighted by how many tiles it stands for. Tiles corrected while browsing
are listed too, but they were picked for looking wrong, so no rate can be based on them.

Writes report.txt and labels.csv (every answer with the tile's measurements) to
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

INK, RBC, GLASS = 1, 2, 4  # bits in the review's masks
MASKED, BLOOD = 1, 2  # values in the corrected marks
CORRECTIONS_FORMAT = 1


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
    """The answers of one slide, its corrected masks' pixel counts, and how many tiles
    of the random check have no answer yet."""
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

    answers = {(t["col"], t["row"]): t for t in corrections["tiles"]}
    sample = {(t["col"], t["row"]): t for t in corrections["sample"]}
    # A stratum is a result at the time the sample was drawn. With only some of its tiles
    # answered (they come in random order), those stand for all of it.
    answered = Counter(
        s["stratum"]
        for key, s in sample.items()
        if key in answers and answers[key]["verdict"] != "unsure"
    )
    rows = []
    for key, answer in answers.items():
        tile = tiles[key]
        drawn = sample.get(key)
        known = drawn is not None and answer["verdict"] != "unsure"
        rows.append(
            {
                "slide": folder.name,
                "col": key[0],
                "row": key[1],
                "result": tile["status"],
                "should_be": answer["verdict"],
                "reason": answer.get("reason") or "",
                "random": int(drawn is not None),
                "weight": drawn["stratum_size"] / answered[drawn["stratum"]]
                if known
                else 0.0,
                **{
                    k: v
                    for k, v in tile.items()
                    if k not in ("col", "row", "x", "y", "status")
                },
            }
        )
    masks = []
    with ZipFile(review / "masks.zip") as file:
        names = set(file.namelist())
        bits = INK | (GLASS if manifest["filters"].get("mask_background") else 0)

        def by_rules(name: str) -> tuple[np.ndarray, np.ndarray]:
            """The rules' marks of a tile, and where its glass is."""
            with file.open(name) as stream:
                found = np.asarray(Image.open(stream))
            marks = np.where(
                (found & bits) > 0, MASKED, np.where(found & RBC, BLOOD, 0)
            )
            return marks, (found & GLASS) > 0

        for path in sorted(folder.glob("*_*.png")):
            if path.name not in names:
                notes.append(f"{folder.name} {path.stem}: marks skipped, no image")
                continue
            truth, (found, _) = np.asarray(Image.open(path)), by_rules(path.name)
            if truth.shape != found.shape:
                notes.append(f"{folder.name} {path.stem}: marks skipped, other size")
                continue
            masks.append(
                {
                    kind: {
                        "should": int((truth == value).sum()),
                        "missed": int(((truth == value) & (found != value)).sum()),
                        "others": int((truth != value).sum()),
                        "extra": int(((found == value) & (truth != value)).sum()),
                    }
                    for kind, value in (("masked", MASKED), ("blood", BLOOD))
                }
            )
        # How much tissue is left is what "too little tissue" is about. With the corrected
        # marks if there are any, so it doesn't depend on the rules' mistakes.
        for row in rows:
            name = f"{row['col']}_{row['row']}.png"
            if name in names:
                marks, glass = by_rules(name)
                if (folder / name).exists():
                    marks = np.asarray(Image.open(folder / name))
                row["tissue_before"] = round(float((~glass).mean()), 4)
                row["tissue_after"] = round(
                    float((~glass & (marks != MASKED)).mean()), 4
                )
    return rows, masks, len(sample.keys() - answers.keys())


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def report(
    rows: list[dict], masks: list[dict], unchecked: int, notes: list[str]
) -> str:
    kept = lambda r: r["result"] == "kept"  # noqa: E731
    wrong = lambda r: kept(r) != (r["should_be"] == "keep")  # noqa: E731
    lines = []
    sure = [r for r in rows if r["random"] and r["should_be"] != "unsure"]
    unsure = sum(r["should_be"] == "unsure" for r in rows)
    lines.append(
        f"RANDOM CHECK: {len(sure)} tiles answered on {len({r['slide'] for r in sure})} "
        f"slides, {unchecked} still to do"
    )
    if sure and unchecked:
        lines.append(
            "Finish it before relying on the rates: unanswered results are missing."
        )
    if sure:
        lines += [
            "",
            f"{'Result':<24}{'checked':>8}{'wrong':>7}{'share wrong':>13}   95% range",
        ]
        by_result = defaultdict(list)
        for row in sure:
            by_result[row["result"]].append(row)
        for result, group in sorted(
            by_result.items(), key=lambda g: (g[0] != "kept", -sum(map(wrong, g[1])))
        ):
            share, low, high = rate(group, wrong)
            lines.append(
                f"{result:<24}{len(group):>8}{sum(map(wrong, group)):>7}"
                f"{percent(share):>13}   {percent(low)} to {percent(high)}"
            )
        lines.append("")
        for text, group in (
            (
                "Good tiles the rules drop",
                [r for r in sure if r["should_be"] == "keep"],
            ),
            ("Bad tiles among those kept", [r for r in sure if kept(r)]),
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
    reasons = Counter(
        (r["result"], r["should_be"], r["reason"])
        for r in rows
        if r["should_be"] != "unsure" and wrong(r)
    )
    lines += ["", "ALL MISTAKES FOUND (random check and browsing)"]
    if reasons:
        for (result, verdict, reason), n in reasons.most_common():
            why = f" ({reason})" if reason else ""
            lines.append(f"{n:>5}  {result}, should be {verdict}{why}")
    else:
        lines.append("    none")
    if unsure:
        lines.append(f"{unsure:>5}  marked unsure, not scored")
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
        "--corrections", type=Path, help="default: <reviews>/corrections"
    )
    args = parser.parse_args()
    corrections = args.corrections or args.reviews / "corrections"
    rows, masks, notes, unchecked = [], [], [], 0
    for file in sorted(corrections.glob("*/corrections.json")):
        slide_rows, slide_masks, left = read_slide(file.parent, args.reviews, notes)
        rows += slide_rows
        masks += slide_masks
        unchecked += left
    if not rows and not masks and not notes:
        raise SystemExit(f"No corrections in {corrections} yet")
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
