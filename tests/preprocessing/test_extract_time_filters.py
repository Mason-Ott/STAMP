"""Masking at extraction time: masked pixels are white, and stay out of the stain fit."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torchstain")

from stamp.preprocessing.data.bags import _sampling_from_json  # noqa: E402
from stamp.preprocessing.pipeline.config import (  # noqa: E402
    FiltersConfig,
    SamplingConfig,
)
from stamp.preprocessing.pipeline.plan import (  # noqa: E402
    _filters_identity,
    _sampling_identity,
    _stain_identity,
    layout_for,
    prepare_run,
)
from stamp.preprocessing.slides.filters import (  # noqa: E402
    PenRule,
    background_mask,
    pen_kind,
)
from stamp.preprocessing.stain import Macenko, Reinhard  # noqa: E402
from stamp.preprocessing.steps.extract import (  # noqa: E402
    ExtractionSettings,
    prepare_tile,
)

from .test_filters import solid  # noqa: E402
from .test_pipeline import read_folder, run  # noqa: E402
from .test_stain import EOSIN, HEMATOXYLIN, stained  # noqa: E402


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    path = tmp_path / "reference.png"
    stained(HEMATOXYLIN, EOSIN, seed=0).save(path)
    return path


# --- the background mask -----------------------------------------------------


def test_background_mask_marks_glass_and_fills_small_patches():
    tile = np.full((40, 40, 3), (200, 100, 150), np.uint8)  # tissue
    tile[:, 20:] = 250  # glass on the right half
    tile[5:8, 5:8] = 250  # a 9 pixel pale patch inside the tissue
    image = Image.fromarray(tile)

    plain = background_mask(image, cutoff=220)
    assert plain[:, 20:].all() and plain[5:8, 5:8].all()
    assert plain.sum() == 40 * 20 + 9

    filled = background_mask(image, cutoff=220, fill_holes_px=50)
    assert filled[:, 20:].all()  # the big area stays background
    assert not filled[5:8, 5:8].any()  # the small patch is tissue again


def test_pen_kind_only_looks_for_the_kinds_asked():
    black = solid((10, 10, 10))
    assert pen_kind(black, PenRule()) == "black pen"
    assert pen_kind(black, PenRule(), kinds=("blue pen", "red pen")) is None
    assert pen_kind(black, PenRule(), kinds=("black pen",)) == "black pen"


# --- stain normalisation on part of a tile -----------------------------------


@pytest.mark.parametrize("method", [Macenko, Reinhard])
def test_normalisation_estimates_from_the_valid_pixels_only(method, reference: Path):
    normaliser = method(Image.open(reference))
    stain = np.asarray(stained(HEMATOXYLIN, EOSIN, seed=1, size=64))
    valid = np.zeros((64, 64), bool)
    valid[:, :32] = True
    # same left half, a different right half that must not matter
    black, white = stain.copy(), stain.copy()
    black[:, 32:] = 0
    white[:, 32:] = 255
    a = np.asarray(normaliser(Image.fromarray(black), valid))
    b = np.asarray(normaliser(Image.fromarray(white), valid))
    assert np.array_equal(a[valid], b[valid])
    assert np.array_equal(a[~valid], black[~valid])  # others left as they were
    # and the valid half is what normalising that half on its own gives
    alone = np.asarray(normaliser(Image.fromarray(stain[:, :32])))
    assert np.array_equal(a[:, :32], alone)


def test_a_tile_with_too_few_valid_pixels_cannot_be_normalised(reference: Path):
    from stamp.preprocessing.stain import StainFailure

    valid = np.zeros((64, 64), bool)
    valid[:2, :2] = True
    with pytest.raises(StainFailure, match="too few"):
        Macenko(Image.open(reference))(stained(HEMATOXYLIN, EOSIN, 1), valid)


# --- what the model sees -----------------------------------------------------


def settings(**kwargs) -> ExtractionSettings:
    return ExtractionSettings(device="cpu", batch_size=4, num_workers=0, **kwargs)


def test_prepare_tile_sets_the_background_to_white():
    tile = np.full((40, 40, 3), (200, 100, 150), np.uint8)
    tile[:, 20:] = 250
    out, normalised = prepare_tile(
        Image.fromarray(tile), None, settings(mask_background=True)
    )
    pixels = np.asarray(out)
    assert (pixels[:, 20:] == 255).all()
    assert np.array_equal(pixels[:, :20], tile[:, :20])
    assert normalised
    # off: the tile is untouched
    out, *_ = prepare_tile(Image.fromarray(tile), None, settings())
    assert np.array_equal(np.asarray(out), tile)


# --- configuration -----------------------------------------------------------


def test_extract_time_settings_are_validated(make_configs):
    with pytest.raises(ValueError, match="white"):
        FiltersConfig(mask_fill="black")
    with pytest.raises(ValueError, match="sample_then_extract"):
        make_configs(order="extract_then_sample", filters={"mask_background": True})


def test_configs_and_bags_recorded_with_the_removed_settings_still_load():
    assert FiltersConfig(pen={}, pen_after_stain=[]).tag == FiltersConfig(pen={}).tag
    assert SamplingConfig(n_tiles=4, spare_tiles=0).tag == SamplingConfig(n_tiles=4).tag
    with pytest.raises(ValueError, match="pen_after_stain was removed"):
        FiltersConfig(pen={}, pen_after_stain=["black pen"])
    with pytest.raises(ValueError, match="spare_tiles was removed"):
        SamplingConfig(spare_tiles=5)
    old = '{"settings": {}, "n_available": 9, "n_unique": 4, "per_slide": [4], "n_spare": %d}'
    assert _sampling_from_json(old % 0).n_unique == 4
    with pytest.raises(ValueError, match="spare"):
        _sampling_from_json(old % 2)


def test_results_masked_with_black_are_not_mixed_with_white_ones():
    white = FiltersConfig(pen_mask={}).model_dump(mode="json")
    assert _filters_identity(white) != _filters_identity({**white, "mask_fill": "black"})
    before_the_setting = {k: v for k, v in white.items() if k != "mask_fill"}
    assert _filters_identity(white) != _filters_identity(before_the_setting)
    # nothing is masked: the fill never mattered
    pen = FiltersConfig(pen={}).model_dump(mode="json")
    assert _filters_identity(pen) == _filters_identity({**pen, "mask_fill": "black"})


def test_the_glass_settings_are_part_of_a_slide_level_stain():
    slide = {"method": "macenko", "reference": "r.png", "scope": "slide"}
    tile = {**slide, "scope": "tile"}
    a = FiltersConfig().model_dump(mode="json")
    for key in ("background_cutoff", "mask_hole_px"):
        assert _stain_identity(slide, a) != _stain_identity(slide, {**a, key: 100})
        assert _stain_identity(tile, a) == _stain_identity(tile, {**a, key: 100})


def test_masking_does_not_rename_shared_folders_or_old_run_identities():
    plain = FiltersConfig(pen={})
    assert FiltersConfig(pen={}, mask_background=True).tag == plain.tag

    recorded = plain.model_dump(mode="json")
    for key in set(recorded) - {"pen", "min_tissue", "background_cutoff"}:
        recorded.pop(key)  # a config recorded before these settings existed
    assert _filters_identity(plain.model_dump(mode="json")) == recorded
    assert (
        _filters_identity(FiltersConfig(mask_background=True).model_dump(mode="json"))
        is not None
    )  # masking alone is a setting that shapes results
    assert "spare_tiles" not in _sampling_identity({"n_tiles": 5, "spare_tiles": 0})


# --- end to end --------------------------------------------------------------


def test_masking_changes_the_features_but_not_the_tiles(
    make_configs, fake_models, reference: Path
):
    stain = {"method": "macenko", "reference": reference}
    sampling = {"n_tiles": 4}
    pre0, base = run(
        make_configs,
        fake_models,
        "base",
        sampling=sampling,
        stain=stain,
        filters={"pen": {}},
    )
    pre, cfg = run(
        make_configs,
        fake_models,
        "masked",
        sampling=sampling,
        stain=stain,
        filters={"pen": {}, "mask_background": True},
    )
    base_bags = read_folder(layout_for(pre0, base).training_bags)
    bags = read_folder(layout_for(pre, cfg).training_bags)
    assert set(bags) == set(base_bags)
    for key, bag in bags.items():
        assert np.array_equal(bag.coords_slide, base_bags[key].coords_slide)
        assert len(bag) == 4
        assert not np.allclose(bag.feats, base_bags[key].feats)
    assert prepare_run(pre, cfg)  # the run folder accepts its own settings again


