"""scripts/average_stain_reference.py: each slide's stain as the pipeline finds it, and a
robust average of them saved as a stain reference."""

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("torchstain")

from stamp.preprocessing.pipeline.config import StainConfig  # noqa: E402
from stamp.preprocessing.stain import Macenko, load_normaliser  # noqa: E402

from .test_stain import EOSIN, HEMATOXYLIN, stained  # noqa: E402

SCRIPT = Path(__file__).parents[2] / "scripts" / "average_stain_reference.py"
_spec = importlib.util.spec_from_file_location("average_stain_reference", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def row(h, e, max_c=(2.0, 1.5)):
    return [*unit(h), *unit(e), *max_c]


def test_group_is_the_letters_before_the_number():
    assert script.group_of("LNM_A0114") == "A"
    assert script.group_of("LNM_W0089") == "W"
    assert script.group_of("AB12") == "AB"


def test_weighted_median():
    assert script.weighted_median(np.array([3.0, 1.0, 2.0]), np.ones(3)) == 2.0
    assert script.weighted_median(np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4)) == 2.5
    # one heavy value wins
    assert script.weighted_median(np.array([1.0, 2.0, 9.0]), np.array([1, 1, 5.0])) == 9.0


def test_groups_weight_lets_every_group_count_the_same():
    groups = ["A"] * 8 + ["W"] * 2
    weights = script.weights_for(groups, "groups")
    assert weights[:8].sum() == pytest.approx(weights[8:].sum())
    assert (script.weights_for(groups, "slides") == 1).all()


def test_target_has_unit_stains_and_odd_slides_do_not_pull_it():
    typical = [row(HEMATOXYLIN + d, EOSIN - d) for d in np.linspace(-0.02, 0.02, 9)]
    odd = [row([0.2, 0.2, 0.9], [0.9, 0.1, 0.1], (9.0, 9.0))] * 4
    values = np.array(typical + odd)
    vectors, max_c = script.combine_stains(values, np.ones(len(values)))
    assert np.linalg.norm(vectors, axis=0) == pytest.approx([1, 1])
    alone, alone_max = script.combine_stains(np.array(typical), np.ones(len(typical)))
    angles = script.angles_to(np.array([[*vectors[:, 0], *vectors[:, 1]]]), alone)
    assert angles.max() < 3  # 4 odd slides of 13 barely move it
    assert max_c == pytest.approx(alone_max, abs=0.01)


def test_saved_target_loads_like_any_saved_reference(tmp_path):
    vectors = np.stack([unit(HEMATOXYLIN), unit(EOSIN)], axis=1)
    path = tmp_path / "stain_reference_test.json"
    Macenko.from_values(vectors.tolist(), [2.0, 1.5]).save(path, source="median of 3 slides", exact=True)
    saved = json.loads(path.read_text())
    assert saved["exact"] is True and saved["source"] == "median of 3 slides"
    assert np.allclose(saved["stain_vectors"], vectors)
    loaded = load_normaliser("macenko", path)
    assert np.allclose(loaded._normalizer.HERef.numpy(), vectors)
    StainConfig(method="macenko", reference=path, scope="slide", rbc="include")
    # it recolours a tile towards the target's stains
    loaded(stained(HEMATOXYLIN, EOSIN, seed=1))


def _write_table(folder: Path, rows: dict[str, list[float]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "slide_stains.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, script.COLUMNS)
        writer.writeheader()
        for slide_id, values in rows.items():
            writer.writerow(
                {"slide_id": slide_id, "group": script.group_of(slide_id),
                 **dict(zip(script.STAIN_COLUMNS, values)),
                 "n_tiles": 250, "n_tissue_pixels": 1000, "seconds": 1}
            )


def _combine(folder: Path, refs: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, SCRIPT, "combine", "--out-dir", folder, "--reference-dir", refs, *extra],
        capture_output=True, text=True,
    )


def test_combine_writes_the_reference_and_never_overwrites_another_target(tmp_path):
    table, refs = tmp_path / "table", tmp_path / "refs"
    refs.mkdir()
    rows = {f"LNM_A{i:04d}": row(HEMATOXYLIN, EOSIN) for i in range(3)}
    rows["LNM_W0001"] = row(HEMATOXYLIN, [0.2, 0.8, 0.56])
    _write_table(table, rows)
    result = _combine(table, refs, "--weight", "groups")
    assert result.returncode == 0, result.stderr
    (path,) = refs.glob("*.json")
    assert path.name == "stain_reference_median4_groups.json"
    saved = json.loads(path.read_text())
    assert "4 slides" in saved["source"] and "LNM_" not in json.dumps(saved)
    assert _combine(table, refs, "--weight", "groups").returncode == 0  # same numbers: fine
    _write_table(table, {k: row(HEMATOXYLIN, [0.3, 0.7, 0.6]) for k in rows})
    clash = _combine(table, refs, "--weight", "groups", "--name", path.stem)
    assert clash.returncode != 0 and "other numbers" in clash.stderr
    assert json.loads(path.read_text()) == saved


def _config(dataset, make_configs, tmp_path) -> Path:
    reference = tmp_path / "reference.png"
    stained(HEMATOXYLIN, EOSIN, seed=0, size=128).save(reference)
    pre, cfg = make_configs(
        stain={"method": "macenko", "reference": reference, "scope": "slide",
               "slide_tiles": 20, "rbc": "raw", "rbc_min_px": 15},
    )
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(
        {"preprocessing": pre.model_dump(mode="json"), "pipeline": cfg.model_dump(mode="json")}
    ))
    return config


def test_estimate_is_the_pipelines_own_slide_stain_with_rbc_include(dataset, make_configs, tmp_path):
    from stamp.preprocessing.pipeline.plan import extraction_settings
    from stamp.preprocessing.steps import extract, tile

    config = _config(dataset, make_configs, tmp_path)
    pre, cfg = script.load_config(config)
    assert cfg.stain.rbc == "include"
    slide = dataset.wsi_dir / "S3.tiff"
    cache = tile.ensure_tile_cache(  # the tests' slides are tiled here; the script never tiles
        slide, tile.TilingSettings.from_config(pre, cache_dir=pre.cache_dir, drop_edge_tiles=True, overview_dir=None)
    )
    assert script.cache_file_of(slide, pre) == cache

    out = tmp_path / "out"
    command = [sys.executable, SCRIPT, "estimate", "--config", config, "--out-dir", out, "--workers", "1"]
    subprocess.run([*command, "--slides", "S3", "NOPE"], check=True)
    (got,) = script.read_table(out / "slide_stains.csv")
    failed = {r["slide_id"]: r["error"] for r in script.read_table(out / "failed.csv")}
    assert set(failed) == {"NOPE"}

    settings = extraction_settings(pre, cfg)
    fit = extract._fit_slide_stain(str(cache), settings, extract._normaliser(settings), None, None, pre.tile_size_px)
    expected = [*fit.stain_vectors[:, 0], *fit.stain_vectors[:, 1], *fit.max_concentration]
    assert [float(got[c]) for c in script.STAIN_COLUMNS] == pytest.approx([float(v) for v in expected], abs=1e-5)

    # a second run does not redo a slide, and refuses other settings for the same table
    subprocess.run([*command, "--slides", "S3"], check=True)
    assert len(script.read_table(out / "slide_stains.csv")) == 1
    other = yaml.safe_load(config.read_text())
    other["pipeline"]["stain"]["slide_tiles"] = 30
    config.write_text(yaml.safe_dump(other))
    assert subprocess.run([*command, "--slides", "S3"], capture_output=True).returncode != 0


def test_compare_works_on_tiles_of_448_px(dataset, make_configs, tmp_path):
    """The pen mask is found on a 224 px copy; the compared tiles keep their size."""
    from stamp.preprocessing.steps import tile

    reference = tmp_path / "reference.png"
    stained(HEMATOXYLIN, EOSIN, seed=0, size=128).save(reference)
    pre, cfg = make_configs(
        stain={"method": "macenko", "reference": reference, "scope": "slide", "slide_tiles": 20},
        filters={"pen_mask": {"black_lines": True}},
    )
    pre = pre.model_copy(update={"tile_size_px": 448, "cache_dir": tmp_path / "cache"})
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(
        {"preprocessing": pre.model_dump(mode="json"), "pipeline": cfg.model_dump(mode="json")}
    ))
    tile.ensure_tile_cache(
        dataset.wsi_dir / "S3.tiff",
        tile.TilingSettings.from_config(pre, cache_dir=pre.cache_dir, drop_edge_tiles=True, overview_dir=None),
    )
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, SCRIPT.with_name("compare_stain_targets.py"), "--config", config,
         "--out-dir", out, "--condition", "raw:none", "--condition", "current:config",
         "--slides", "S3", "--tiles", "2", "--min-tissue", "0.05", "--workers", "1"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert {r["condition"] for r in script.read_table(out / "slides.csv")} == {"raw", "current"}
    with np.load(out / "tiles" / "S3.npz") as tiles:
        assert tiles["raw"].shape[1:] == (448, 448, 3)
