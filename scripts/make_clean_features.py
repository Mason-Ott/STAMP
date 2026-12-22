"""Build a new experiment folder that reuses an experiment's slide features and
tile positions, minus the slides in an exclusion file.

    python scripts/make_clean_features.py --dry-run
    python scripts/make_clean_features.py

The original folders are never modified: the new experiment gets symlinks to
the kept slides' files, plus a clinical table without the excluded slides (so a
patient left with no slides disappears entirely).

Exclusion file (configs/excluded_slides.txt): `## section` headers, one slide
(`A0036`) or pair (`A0242 & A0243`) per line, IDs without the `LNM_` prefix.
Everything in the `duplicates` section keeps its first slide and drops the
second, unless that pair is also listed as a pair in another section; then both
slides go. Every other section removes all slides it names.
"""

import argparse
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("STAMP_DATASET_ROOT", "."))  # dataset folder (set STAMP_DATASET_ROOT)
PIPELINE = ROOT / "patient_pipeline"
EXTRACTOR = "conch1_5"
DUPLICATES = "duplicates"


def parse_exclusions(path: Path) -> dict[str, list[tuple[str, ...]]]:
    """Section name -> entries, each a tuple of one slide or a pair of slides."""
    sections: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    section = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("## "):
            section = line[3:].strip()
        elif line and not line.startswith("#"):
            if section is None:
                raise ValueError(f"entry before any `## section`: {line!r}")
            found = re.findall(r"[ACW]\d{4}", line)
            if not found:
                raise ValueError(f"no slide ID in line: {line!r}")
            # `A0248 & A0248` is a typo for one slide: collapse repeats
            sections[section].append(tuple(dict.fromkeys(f"LNM_{s}" for s in found)))
    return sections


def excluded_slides(sections: dict[str, list[tuple[str, ...]]]) -> set[str]:
    other_pairs = {
        frozenset(entry)
        for name, entries in sections.items()
        if name != DUPLICATES
        for entry in entries
        if len(entry) > 1
    }
    excluded = {s for name, entries in sections.items() if name != DUPLICATES
                for entry in entries for s in entry}
    for entry in sections.get(DUPLICATES, []):
        if frozenset(entry) not in other_pairs:
            excluded.update(entry[1:])  # keep the first of the pair
    return excluded


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", default="sampling_comparison_full")
    parser.add_argument(
        "--tiling",
        default="256um_224px_d82e0c",
        help="shared folder key of the features to reuse, e.g. 128um_224px_d82e0c",
    )
    parser.add_argument("--target", default="sampling_comparison_clean")
    parser.add_argument(
        "--exclusions", type=Path, default=Path("configs/excluded_slides.txt")
    )
    parser.add_argument("--clinical-table", type=Path, default=ROOT / "dataset.csv")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source, target = PIPELINE / args.source, PIPELINE / args.target
    folders = [
        Path("shared/tile_positions") / args.tiling,
        Path("shared/slide_features") / EXTRACTOR / args.tiling,
    ]
    for folder in folders:
        if not (source / folder).is_dir():
            raise SystemExit(f"missing source folder: {source / folder}")

    excluded = excluded_slides(parse_exclusions(args.exclusions))
    with args.clinical_table.open(newline="") as f:
        reader = csv.DictReader(f)
        fieldnames, rows = list(reader.fieldnames or []), list(reader)

    in_table = {r["slide_id"] for r in rows}
    unknown = sorted(excluded - in_table)
    kept_rows = [r for r in rows if r["slide_id"] not in excluded]
    key = lambda r: (r["hospital"], r["patient_id"])  # noqa: E731
    lost = sorted(set(map(key, rows)) - set(map(key, kept_rows)))

    print(f"slides in table: {len(rows)}, excluded: {len(excluded & in_table)}, "
          f"kept: {len(kept_rows)}")
    print(f"patients: {len(set(map(key, rows)))} -> {len(set(map(key, kept_rows)))}"
          f" (removed entirely: {len(lost)})")
    for hospital, patient in lost:
        print(f"  removed patient {hospital}_{patient}")
    for slide in unknown:
        print(f"  WARNING: {slide} is in the exclusion file but not in the table")
    for label in sorted({r["label"] for r in rows}):
        before = len({key(r) for r in rows if r["label"] == label})
        after = len({key(r) for r in kept_rows if r["label"] == label})
        print(f"  label {label}: {before} -> {after} patients")

    if args.dry_run:
        print("dry run: nothing written")
        return

    kept = {r["slide_id"] for r in kept_rows}
    for folder in folders:
        (target / folder).mkdir(parents=True, exist_ok=True)
        made = 0
        for file in sorted((source / folder).glob("*.h5")):
            if file.stem in kept:
                link = target / folder / file.name
                if not link.is_symlink() and not link.exists():
                    link.symlink_to(file)
                    made += 1
        print(f"{target / folder}: {made} new links")

    table = target / "clinical_table_clean.csv"
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)
    print(f"clinical table: {table}")


if __name__ == "__main__":
    main()
