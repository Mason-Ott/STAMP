"""Scores of the tile rules, on a slide small enough to work out by hand."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

SCRIPT = Path(__file__).parents[2] / "scripts" / "score_tile_rules.py"
SIZE = {"width": 1000, "height": 100, "tile_px": 10}


def _write(
    root: Path, statuses: list[str], sample: list, tissue: dict[int, int]
) -> None:
    """A slide with one row of tiles, and corrected marks that leave some rows of tissue
    (out of 10) in a few of them."""
    review, folder = root / "S", root / "corrections" / "S"
    review.mkdir()
    folder.mkdir(parents=True)
    filters = {"min_tissue_after_masking": 0.3}
    (review / "manifest.json").write_text(json.dumps({**SIZE, "filters": filters}))
    with (review / "tiles.csv").open("w") as file:
        file.write("col,row,x,y,status,black\n")
        for col, status in enumerate(statuses):
            file.write(f"{col},0,{col * 10},0,{status},0.1\n")
    empty = root / "empty.png"
    Image.fromarray(np.zeros((10, 10), np.uint8)).save(empty)
    with ZipFile(review / "masks.zip", "w") as file:
        for col in range(len(statuses)):
            file.write(empty, f"{col}_0.png")
    for col, rows in tissue.items():
        marks = np.ones((10, 10), np.uint8)
        marks[:rows] = 0
        Image.fromarray(marks).save(folder / f"{col}_0.png")
    (folder / "corrections.json").write_text(
        json.dumps(
            {
                "format": 1,
                "slide": "S.svs",
                **SIZE,
                "sample": [
                    {"col": c, "row": 0, "stratum": s, "stratum_size": n}
                    for c, s, n in sample
                ],
                "tiles": [],
            }
        )
    )


def _run(root: Path) -> str:
    command = [sys.executable, SCRIPT, "--reviews", root]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def test_weights(tmp_path) -> None:
    # 80 kept tiles, of which 2 sampled; 10 with too little tissue, of which 2 sampled
    low = "too little tissue"
    _write(
        tmp_path,
        ["kept"] * 80 + [low] * 10 + ["blurred"],
        [(0, "kept", 80), (1, "kept", 80), (80, low, 10), (81, low, 10)],
        {
            0: 10,
            1: 3,  # exactly the limit is enough
            80: 5,  # wrong: stands for 5 tiles
            81: 2,
            5: 1,  # found while browsing: must not change any rate
            90: 10,  # blurred stays dropped
        },
    )
    text = _run(tmp_path)
    assert "4 tiles checked on 1 slides, 0 still to do" in text
    # 5 good tiles lost out of 80 + 5
    assert f"enough tissue that the rules drop: {100 * 5 / 85:.1f}%" in text
    assert "too little tissue among those kept: 0.0%" in text
    assert "1  kept, should be too little tissue" in text
    assert "1  too little tissue, should be kept" in text
    assert "1  not judged" in text
    with (tmp_path / "scores" / "labels.csv").open() as file:
        rows = {int(r["col"]): r for r in csv.DictReader(file)}
    weights = {col: float(r["weight"]) for col, r in rows.items()}
    assert weights == {0: 40, 1: 40, 80: 5, 81: 5, 5: 0, 90: 0}
    assert rows[90]["should_be"] == ""
    assert rows[0]["black"] == "0.1"


def test_unchecked(tmp_path) -> None:
    """The checked tiles stand for the others too, and blurred ones aren't waited for."""
    _write(
        tmp_path,
        ["kept"] * 90 + ["blurred"],
        [*((c, "kept", 90) for c in range(3)), (90, "blurred", 1)],
        {0: 10, 2: 0},
    )
    text = _run(tmp_path)
    assert "2 tiles checked on 1 slides, 1 still to do" in text
    assert "too little tissue among those kept: 50.0%" in text


def test_old_answers_and_no_limit(tmp_path) -> None:
    _write(tmp_path, ["kept"] * 2, [(0, "kept", 2)], {0: 0})
    file = tmp_path / "corrections" / "S" / "corrections.json"
    content = json.loads(file.read_text())
    content["tiles"] = [{"col": 1, "row": 0, "verdict": "drop"}]
    file.write_text(json.dumps(content))
    manifest = tmp_path / "S" / "manifest.json"
    manifest.write_text(json.dumps({**SIZE, "filters": {}}))
    text = _run(tmp_path)
    assert "1 old keep/drop answers without marks are not used" in text
    assert "no min_tissue_after_masking" in text
    assert "0 tiles checked" in text
    assert "MARKS: 1 tiles" in text


def test_marks(tmp_path) -> None:
    _write(tmp_path, ["kept"], [], {})
    found, truth = np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.uint8)
    found[:4] = 1  # ink in rows 0-3
    found[9] = 2  # blood in row 9
    found[8] = 4  # glass in row 8
    truth[2:7] = 1
    truth[7] = 2
    path = tmp_path / "corrections" / "S" / "0_0.png"
    Image.fromarray(truth).save(path)
    Image.fromarray(found).save(tmp_path / "0_0.png")
    with ZipFile(tmp_path / "S" / "masks.zip", "w") as file:
        file.write(tmp_path / "0_0.png", "0_0.png")
    text = _run(tmp_path)
    assert "Not tissue: the rules miss 60.0% of it" in text  # rows 4-6 of 2-6
    assert "Not tissue: the rules wrongly mark 40.0% of the rest" in text  # 0-1 of 5
    assert "Blood: the rules miss 100.0% of it" in text  # row 7
    assert "Blood: the rules wrongly mark 11.1% of the rest" in text  # row 9 of 9
    (row,) = csv.DictReader((tmp_path / "scores" / "labels.csv").open())
    assert row["tissue_before"] == "0.9"  # all but the glass
    assert row["tissue_after"] == "0.4"  # also without the 5 rows that should be masked


@pytest.mark.parametrize("change", [{"tile_px": 20}, {"width": 5}])
def test_other_grid_is_skipped(tmp_path, change) -> None:
    _write(tmp_path, ["kept"], [], {0: 0})
    manifest = tmp_path / "S" / "manifest.json"
    manifest.write_text(json.dumps({**SIZE, "filters": {}, **change}))
    assert "skipped, its review has another size or tile grid" in _run(tmp_path)


@pytest.mark.parametrize("zipped", [False, True])
def test_kinds_of_not_tissue(tmp_path, zipped) -> None:
    """Every kind counts as not tissue, in both of QuPath's layouts."""
    _write(tmp_path, ["kept"], [(0, "kept", 1)], {0: 10})
    marks = np.zeros((10, 10), np.uint8)
    marks[0], marks[1], marks[2], marks[3:8] = 3, 4, 5, 1  # 2 rows of tissue are left
    folder, review = tmp_path / "corrections" / "S", tmp_path / "S"
    Image.fromarray(marks).save(folder / "0_0.png")
    if zipped:
        with ZipFile(review / "my-work.zip", "w") as file:
            for path in folder.iterdir():
                file.write(path, path.name)
                path.unlink()
        folder.rmdir()
        with ZipFile(review / "tiling.zip", "w") as file:
            for name in ("manifest.json", "tiles.csv"):
                file.write(review / name, name)
                (review / name).unlink()
            with ZipFile(review / "masks.zip") as masks:
                file.writestr("masks/0_0.png", masks.read("0_0.png"))
            (review / "masks.zip").unlink()
    report = _run(tmp_path)
    assert "kept, should be too little tissue" in report
    assert "Not tissue: the rules miss 100.0% of it" in report
    for kind in ("black pen", "coloured pen", "fold", "other"):
        assert f"of it {kind}: the rules miss 100.0%" in report
