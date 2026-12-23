"""The export for the QuPath tile-review extension shows what the pipeline does."""

import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import openslide
import pytest
import yaml
from PIL import Image

from stamp.preprocessing.slides.tile_cache import read_tile_positions

SCRIPT = Path(__file__).parents[2] / "scripts" / "export_tile_review.py"


def test_export(dataset, make_configs, tmp_path) -> None:
    pre, cfg = make_configs(filters={"min_he_fraction": 0.5})
    slide_path = dataset.wsi_dir / "S3.tiff"
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "preprocessing": pre.model_dump(mode="json"),
                "pipeline": cfg.model_dump(mode="json"),
            }
        )
    )
    command = [sys.executable, SCRIPT, "--config", config, "--workers", "2"]
    subprocess.run([*command, "--out-dir", tmp_path / "review", "S3"], check=True)

    folder = tmp_path / "review" / "S3"
    manifest = json.loads((folder / "manifest.json").read_text())
    rows = list(csv.DictReader((folder / "tiles.csv").open()))
    assert (manifest["width"], manifest["height"]) == (1024, 1024)
    assert manifest["tile_px"] == 128
    assert len(rows) == manifest["columns"] * manifest["rows"] == 64
    assert sum(manifest["counts"].values()) == 64

    status = {(int(r["col"]), int(r["row"])): r["status"] for r in rows}
    # The tiles with a result are exactly those the tiler kept. Of the synthetic tissue
    # that is the rim: noise has no edges at the low resolution the tiler looks at.
    (cache,) = dataset.cache_dir.glob("S3.*.zip")
    cached = {(round(x / 64), round(y / 64)) for x, y in read_tile_positions(cache)}
    assert {k for k, v in status.items() if v == "low H&E colour"} == cached
    assert {v for k, v in status.items() if k not in cached} == {
        "background: no texture"
    }

    # Every tile with an image has its row filled in, and the other way round
    with (
        ZipFile(folder / "final.zip") as finals,
        ZipFile(folder / "masks.zip") as masks,
    ):
        with_image = {f"{r['col']}_{r['row']}" for r in rows if r["normalised"]}
        assert {Path(n).stem for n in finals.namelist()} == with_image
        assert {Path(n).stem for n in masks.namelist()} == with_image
        final = Image.open(io.BytesIO(finals.read("3_2.jpg")))
    assert Image.open(folder / "overview.png").size == (8 * 32, 8 * 32)

    # Without masking or stain normalisation the final tile is the slide at that place
    slide = openslide.open_slide(slide_path)
    raw = slide.read_region((3 * 128, 2 * 128), 0, (128, 128)).convert("RGB")
    raw = np.asarray(raw.resize(final.size, Image.BOX), float)
    assert abs(np.asarray(final, float) - raw).mean() < 15


@pytest.mark.parametrize("name", ["", "-448"])
def test_config_from_another_machine(dataset, tmp_path, name) -> None:
    """The configs in docs/ have the lab's paths. They must still work for one slide."""
    config = SCRIPT.parents[1] / "docs" / f"tile-quality{name}-config.yaml"
    command = [sys.executable, SCRIPT, "--config", config, "--workers", "2"]
    command += ["--out-dir", tmp_path, "--tag", "abc", dataset.wsi_dir / "S1.tiff"]
    for _ in range(2):  # the second run replaces the first
        subprocess.run(command, check=True)
    manifest = json.loads((tmp_path / "S1" / "manifest.json").read_text())
    assert manifest["tag"] == "abc"
    assert manifest["warnings"] == []  # the saved stain reference is exact
    assert manifest["stain"]["method"] == "macenko"
    assert not list(tmp_path.glob(".S1.*"))


def test_large_tiles(dataset, make_configs, tmp_path) -> None:
    """The final tile has the model's size, the masks the size the rules look at."""
    pre, cfg = make_configs()
    pre = pre.model_copy(update={"tile_size_px": 448, "cache_dir": tmp_path / "cache"})
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "preprocessing": pre.model_dump(mode="json"),
                "pipeline": cfg.model_dump(mode="json"),
            }
        )
    )
    command = [sys.executable, SCRIPT, "--config", config, "--workers", "2"]
    subprocess.run([*command, "--out-dir", tmp_path / "review", "S3"], check=True)
    for name, size in (("final.zip", 448), ("masks.zip", 224)):
        with ZipFile(tmp_path / "review" / "S3" / name) as file:
            assert file.namelist()
            for tile in file.namelist():
                assert Image.open(io.BytesIO(file.read(tile))).size == (size, size)


def test_other_thresholds(dataset, make_configs, tmp_path) -> None:
    """Trying a threshold in QuPath gives what an export with that threshold gives."""

    def export(name: str, **filters) -> tuple[dict, dict]:
        pre, cfg = make_configs(filters=filters)
        config = tmp_path / f"{name}.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "preprocessing": pre.model_dump(mode="json"),
                    "pipeline": cfg.model_dump(mode="json"),
                }
            )
        )
        command = [sys.executable, SCRIPT, "--config", config, "--workers", "2"]
        subprocess.run([*command, "--out-dir", tmp_path / name, "S3"], check=True)
        folder = tmp_path / name / "S3"
        rows = csv.DictReader((folder / "tiles.csv").open())
        return json.loads((folder / "manifest.json").read_text()), {
            (r["col"], r["row"]): r for r in rows if r["normalised"]
        }

    quality = {"min_texture": 8.0}
    manifest, tiles = export("a", min_tissue_after_masking=0.99, tile_quality=quality)
    assert tiles
    assert 220 in manifest["cutoffs"]
    for cutoff, least in ((220, 0.05), (200, 0.6), (180, 0.3)):
        _, expected = export(
            f"b{cutoff}",
            min_tissue_after_masking=least,
            background_cutoff=cutoff,
            tile_quality=quality,
        )
        for key, tile in tiles.items():
            if float(tile[f"tissue_{cutoff}"]) < least:
                status = "too little tissue"
            elif int(float(tile["otherwise"])):
                status = manifest["otherwise"][int(float(tile["otherwise"])) - 1]
            else:
                status = "kept"
            assert status == expected[key]["status"]
