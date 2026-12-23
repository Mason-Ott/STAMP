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


def _write(root: Path, statuses: list[str], sample: list, tiles: list) -> None:
    review, folder = root / "S", root / "corrections" / "S"
    review.mkdir()
    folder.mkdir(parents=True)
    (review / "manifest.json").write_text(json.dumps({**SIZE, "filters": {}}))
    with (review / "tiles.csv").open("w") as file:
        file.write("col,row,x,y,status,black\n")
        for col, status in enumerate(statuses):
            file.write(f"{col},0,{col * 10},0,{status},0.1\n")
    with ZipFile(review / "masks.zip", "w"):
        pass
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
                "tiles": [
                    {"col": c, "row": 0, "verdict": v, "reason": r} for c, v, r in tiles
                ],
            }
        )
    )


def _run(root: Path) -> str:
    command = [sys.executable, SCRIPT, "--reviews", root]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def test_weights(tmp_path) -> None:
    # 80 kept tiles, of which 2 sampled; 10 blurred, of which 2 sampled
    statuses = ["kept"] * 80 + ["blurred"] * 10
    _write(
        tmp_path,
        statuses,
        [(0, "kept", 80), (1, "kept", 80), (80, "blurred", 10), (81, "blurred", 10)],
        [
            (0, "keep", None),
            (1, "keep", None),
            (80, "keep", None),  # wrong: stands for 5 tiles
            (81, "drop", "blurred"),
            (5, "drop", "blurred"),  # found while browsing: must not change any rate
        ],
    )
    text = _run(tmp_path)
    # 5 good tiles lost out of 80 + 5
    assert f"Good tiles the rules drop: {100 * 5 / 85:.1f}%" in text
    assert "Bad tiles among those kept: 0.0%" in text
    assert "kept, should be drop (blurred)" in text
    rows = list(csv.DictReader((tmp_path / "scores" / "labels.csv").open()))
    assert [float(r["weight"]) for r in rows] == [40, 40, 5, 5, 0]
    assert rows[0]["black"] == "0.1"


def test_unsure_and_unanswered(tmp_path) -> None:
    """The answered tiles stand for the unsure and unanswered ones too."""
    _write(
        tmp_path,
        ["kept"] * 90,
        [(c, "kept", 90) for c in range(4)],
        [(0, "keep", None), (1, "unsure", None), (2, "drop", "ink")],
    )
    text = _run(tmp_path)
    assert "2 tiles answered on 1 slides, 1 still to do" in text
    assert "Bad tiles among those kept: 50.0%" in text
    assert "1  marked unsure" in text


def test_marks(tmp_path) -> None:
    _write(tmp_path, ["kept"], [], [(0, "keep", None)])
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
    _write(tmp_path, ["kept"], [], [(0, "drop", None)])
    manifest = tmp_path / "S" / "manifest.json"
    manifest.write_text(json.dumps({**SIZE, "filters": {}, **change}))
    assert "skipped, its review has another size or tile grid" in _run(tmp_path)
