"""Training the ink model on corrections: what is read, and what is scored."""

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import tifffile
import torch
from PIL import Image

from stamp.preprocessing.slides.ink_model import (
    InkModel,
    ink_probability,
    load_ink_model,
    save_ink_model,
)

SCRIPT = Path(__file__).parents[2] / "scripts" / "train_ink_model.py"
spec = importlib.util.spec_from_file_location("train_ink_model", SCRIPT)
assert spec is not None and spec.loader is not None
script = importlib.util.module_from_spec(spec)
sys.modules["train_ink_model"] = script
spec.loader.exec_module(script)

PX, TILES = 64, 8


def _slide(root: Path, name: str, seed: int) -> None:
    """A row of pink tiles. The even ones have a black bar, which the rules don't find."""
    rng = np.random.default_rng(seed)
    image = np.full((PX, PX * TILES, 3), (220, 150, 190), np.uint8)
    image = (image - rng.integers(0, 30, image.shape)).astype(np.uint8)
    truth = np.zeros((PX, PX * TILES), np.uint8)
    for i in range(0, TILES, 2):
        x = i * PX + int(rng.integers(10, 40))
        image[:, x : x + 12] = 20
        truth[:, x : x + 12] = 1
    truth[:10, PX : 2 * PX] = 2  # blood: is tissue
    (root / "wsis").mkdir(exist_ok=True)
    tifffile.imwrite(
        root / "wsis" / f"{name}.tiff",
        image,
        tile=(256, 256),
        photometric="rgb",
        compression="zlib",
    )
    review = root / "reviews" / name
    folder = root / "reviews" / "corrections" / name
    review.mkdir(parents=True)
    folder.mkdir(parents=True)
    size = {"width": PX * TILES, "height": PX, "tile_px": PX}
    filters = {"min_tissue_after_masking": 0.25}
    (review / "manifest.json").write_text(json.dumps({**size, "filters": filters}))
    (folder / "corrections.json").write_text(json.dumps({"format": 1, **size}))
    empty = root / "empty.png"
    Image.fromarray(np.zeros((PX, PX), np.uint8)).save(empty)
    with (
        (review / "tiles.csv").open("w") as table,
        ZipFile(review / "masks.zip", "w") as masks,
    ):
        table.write("col,row,x,y,status\n")
        for i in range(TILES):
            table.write(f"{i},0,{i * PX},0,kept\n")
            masks.write(empty, f"{i}_0.png")
            marks = truth[:, i * PX : (i + 1) * PX]
            Image.fromarray(marks).save(folder / f"{i}_0.png")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    for i, name in enumerate(("a1", "a2", "b1", "b2")):
        _slide(tmp_path, name, i)
    (tmp_path / "clinical.csv").write_text(
        "patient_id,slide_id,label,hospital\n1,a1,0,A\n1,a2,0,A\n2,b1,1,B\n3,b2,1,B\n"
    )
    (tmp_path / "config.yaml").write_text(
        f"preprocessing:\n  wsi_dir: {tmp_path / 'wsis'}\n"
        f"pipeline:\n  clinical_table: {tmp_path / 'clinical.csv'}\n"
    )
    return tmp_path


def _read(data: Path, notes: list[str]):
    clinical = (data / "clinical.csv", script.ClinicalColumns())
    reviews = data / "reviews"
    return script.read_tiles(
        reviews, reviews / "corrections", data / "wsis", clinical, notes
    )


def test_reading(data):
    notes: list[str] = []
    tiles = _read(data, notes)
    assert not notes
    assert len(tiles.names) == 4 * TILES
    assert tiles.has_marks.sum() == 4 * TILES / 2  # blood is not a mark
    # The marks lie on the black bars of the tile that was read for them
    assert tiles.raw[tiles.truth].mean() < 60
    assert tiles.raw[~tiles.truth & ~tiles.edge].mean() > 130
    assert len(set(tiles.patient)) == 3  # a1 and a2 are one patient
    assert set(tiles.hospital) == {"A", "B"}


def test_a_slide_that_cannot_be_used_is_named(data):
    (data / "wsis" / "b2.tiff").unlink()
    notes: list[str] = []
    assert len(_read(data, notes).names) == 3 * TILES
    assert notes == [f"b2: {TILES} tiles skipped, the slide was not found"]


def test_a_slide_without_patient_stops(data):
    table = data / "clinical.csv"
    table.write_text(table.read_text().replace("3,b2,1,B\n", ""))
    with pytest.raises(SystemExit, match="Not in the clinical table: b2"):
        _read(data, [])


def test_scores():
    truth, rules, glass = (np.zeros((2, 32, 32), bool) for _ in range(3))
    truth[0, :16] = True
    rules[0, :8] = True  # misses half
    glass[1, 16:] = True
    rules[1, :8] = True  # half of the tissue
    rules[1, 20:] = True  # on glass: harmless
    tiles = script.Tiles(
        names=[("s", 0, 0), ("t", 0, 0)],
        raw=np.zeros((2, 32, 32, 3), np.uint8),
        truth=truth,
        kinds=truth.astype(np.uint8),
        rules=rules,
        glass=glass,
        judged=np.array([True, True]),
        least=np.array([0.25, 0.3]),
        patient=np.array(["s", "t"]),
        hospital=np.array(["", ""]),
    )
    counts = script.count(tiles, rules)
    assert counts["missed"].tolist() == [8 * 32, 0]
    assert counts["extra"].tolist() == [0, 8 * 32]
    # The first keeps enough tissue either way, the second is wrongly dropped
    assert counts["decision"].tolist() == [False, True]
    # Two rows next to the mark aren't scored
    assert counts["tissue"].tolist() == [14 * 32, 16 * 32]
    perfect = script.count(tiles, truth)
    assert script.shares(perfect) == (0, 0)
    ranges = script.differences(counts, perfect, tiles.patient)
    assert (ranges <= 0).all()


def test_the_sheet_has_only_tiles_with_mistakes(data, tmp_path):
    tiles = _read(data, [])
    script.sheet(tiles, tiles.truth, tmp_path / "none.png")
    assert not (tmp_path / "none.png").exists()
    marks = tiles.truth.copy()
    marks[1] = True  # a tile without marks
    script.sheet(tiles, marks, tmp_path / "one.png")
    assert Image.open(tmp_path / "one.png").width == 4 * (PX + 6)
    assert Image.open(tmp_path / "one.png").height == PX + 24


def test_no_patient_is_in_training_and_test(data, monkeypatch):
    tiles = _read(data, [])
    seen = []

    def train(tiles, use, **_):
        seen.append(set(tiles.patient[use]))
        return None

    monkeypatch.setattr(script, "train", train)
    monkeypatch.setattr(
        script, "ink_probability", lambda _, raw: np.ones(raw.shape[:3])
    )
    folds = [np.flatnonzero(tiles.patient == p) for p in np.unique(tiles.patient)]
    marks = script.held_out(tiles, folds, {})
    assert marks.all()  # every tile was marked
    for fold, trained in zip(folds, seen, strict=True):
        assert not trained & set(tiles.patient[fold])


def test_augmenting_keeps_marks_on_what_they_mark():
    torch.manual_seed(0)
    x = torch.ones(16, 3, 64, 64)
    truth = torch.zeros(16, 64, 64, dtype=torch.bool)
    truth[:, 20:44, 10:30] = True
    x[truth[:, None].expand_as(x)] = 0
    out, marks, valid = script.augment(x, truth, torch.ones_like(truth))
    assert valid.all()
    assert out.mean(1)[marks > 0].mean() < 0.15
    assert out.mean(1)[marks == 0].mean() > 0.85


def test_the_saved_model_is_the_same(tmp_path):
    model = InkModel().eval()
    tiles = np.random.default_rng(0).integers(0, 255, (3, 64, 96, 3), np.uint8)
    save_ink_model(model, tmp_path / "model.pt", {"threshold": 0.5})
    again, info = load_ink_model(tmp_path / "model.pt")
    assert info == {"threshold": 0.5}
    marks = ink_probability(model, tiles)
    assert marks.shape == (3, 64, 96)
    np.testing.assert_allclose(ink_probability(again, tiles), marks, atol=1e-5)


def test_it_learns_what_the_rules_miss(data):
    command = [sys.executable, SCRIPT, "--config", data / "config.yaml"]
    command += ["--reviews", data / "reviews", "--from-scratch", "--device", "cpu"]
    command += ["--steps", "60", "--batch-size", "8", "--folds", "2"]
    subprocess.run(command, check=True)
    (out,) = (data / "reviews" / "ink_model").iterdir()
    # No worst_tiles.png if there are no mistakes
    files = {p.name for p in out.iterdir()} - {"worst_tiles.png"}
    assert files == {"report.txt", "tiles.csv", "model.pt"}
    text = (out / "report.txt").read_text()
    assert "NEW PATIENTS" in text and "NEW HOSPITALS" in text
    assert "too few to rely on" in text
    rows = list(csv.DictReader((out / "tiles.csv").open()))
    assert len(rows) == 4 * TILES
    total = {k: sum(int(r[k]) for r in rows) for k in rows[0] if k.endswith("px")}
    assert total["rules_missed_px"] == total["should_be_marked_px"]
    assert total["model_missed_px"] < 0.3 * total["should_be_marked_px"]
    assert total["model_extra_px"] < 0.1 * total["tissue_px"]
