"""Filtering at extraction time: masking the background, and pen detected on the
stain-normalised tile (with spare tiles taking the place of the tiles removed)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torchstain")

from stamp.preprocessing.data.bags import Bag, SamplingSummary, SlideInfo  # noqa: E402
from stamp.preprocessing.pipeline.config import FiltersConfig  # noqa: E402
from stamp.preprocessing.pipeline.plan import (  # noqa: E402
    _filters_identity,
    _sampling_identity,
    layout_for,
    prepare_run,
)
from stamp.preprocessing.slides.filters import (  # noqa: E402
    PenRule,
    background_mask,
    pen_kind,
)
from stamp.preprocessing.stain import Macenko, Reinhard  # noqa: E402
from stamp.preprocessing.steps import extract  # noqa: E402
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


def test_prepare_tile_sets_the_background_to_black():
    tile = np.full((40, 40, 3), (200, 100, 150), np.uint8)
    tile[:, 20:] = 250
    out, normalised, has_pen = prepare_tile(
        Image.fromarray(tile), None, settings(mask_background=True)
    )
    pixels = np.asarray(out)
    assert (pixels[:, 20:] == 0).all()
    assert np.array_equal(pixels[:, :20], tile[:, :20])
    assert normalised and not has_pen
    # off: the tile is untouched
    out, *_ = prepare_tile(Image.fromarray(tile), None, settings())
    assert np.array_equal(np.asarray(out), tile)


def test_masked_background_is_never_mistaken_for_black_ink():
    kwargs = dict(
        mask_background=True, late_pen=PenRule(), late_pen_kinds=("black pen",)
    )
    glass = solid((250, 250, 250), 64)
    _, _, has_pen = prepare_tile(glass, None, settings(**kwargs))
    assert not has_pen  # all of it is masked to 0, which must not read as ink
    tissue = solid((200, 100, 150), 64)
    assert not prepare_tile(tissue, None, settings(**kwargs))[2]
    ink = solid((10, 10, 10), 64)  # dark but not glass: ink
    assert prepare_tile(ink, None, settings(**kwargs))[2]


def test_pen_is_looked_for_on_the_normalised_tile(reference: Path):
    class Whitens:
        """A normaliser that turns every tile white."""

        def __call__(self, tile, valid=None):
            return Image.new("RGB", tile.size, (255, 255, 255))

    ink = solid((10, 10, 10), 64)
    kwargs = dict(late_pen=PenRule(), late_pen_kinds=("black pen",))
    assert prepare_tile(ink, None, settings(**kwargs))[2]
    assert not prepare_tile(ink, Whitens(), settings(**kwargs))[2]


# --- spare tiles -------------------------------------------------------------


def hand_made_bag(n_sampled: int, n_spare: int) -> Bag:
    info = SlideInfo("s", "s.svs", 0.5, 1000, 1000, "cache.zip", n_tiles=50)
    coords = np.array([[i * 256.0, 0.0] for i in range(n_sampled + n_spare)])
    bag = Bag.for_slide(info, coords, tile_size_um=256.0, tile_size_px=224)
    summary = SamplingSummary({}, 50, n_sampled, [n_sampled], n_spare=n_spare)
    return Bag(**{**bag.__dict__, "sampling": summary})


def flag(monkeypatch, rows: list[int], n: int) -> None:
    flags = np.zeros(n, bool)
    flags[rows] = True
    monkeypatch.setattr(extract, "_classify", lambda bag, r, s: flags[r])


LATE = dict(late_pen=PenRule(), late_pen_kinds=("black pen",))


def test_flagged_tiles_are_replaced_by_the_next_unflagged_spares(monkeypatch):
    bag = hand_made_bag(5, 3)  # tiles 0-4 sampled, 5-7 spare
    flag(monkeypatch, [2, 5], 8)  # tile 2 has pen, and so does the first spare
    result, removed = extract._swap_in_spares(bag, settings(**LATE))
    assert removed == 1
    assert result.coords_slide[:, 0].tolist() == [0, 256, 768, 1024, 1536]
    assert result.sampling.n_spare == 0 and result.sampling.n_unique == 5


def test_without_flags_the_bag_is_just_the_sampled_tiles(monkeypatch):
    bag = hand_made_bag(5, 3)
    flag(monkeypatch, [], 8)
    result, removed = extract._swap_in_spares(bag, settings(**LATE))
    assert removed == 0 and len(result) == 5
    assert result.coords_slide[:, 0].tolist() == [0, 256, 512, 768, 1024]


def test_running_out_of_spares_repeats_tiles_to_keep_the_bag_size(monkeypatch):
    bag = hand_made_bag(5, 3)
    flag(monkeypatch, [0, 1, 5, 6, 7], 8)  # two removed, no spare is clean
    result, removed = extract._swap_in_spares(bag, settings(**LATE))
    assert removed == 2 and len(result) == 5
    assert set(result.coords_slide[:, 0].tolist()) == {512, 768, 1024}


# --- configuration -----------------------------------------------------------


def test_extract_time_settings_are_validated(make_configs, reference: Path):
    stain = {"method": "macenko", "reference": reference}
    with pytest.raises(ValueError, match="needs filters.pen"):
        FiltersConfig(pen_after_stain=["black pen"])
    with pytest.raises(ValueError, match="pen_dilation"):
        FiltersConfig(pen={}, pen_dilation=1, pen_after_stain=["black pen"])
    # without stain normalisation the tile is checked as it is, after sampling
    _, unstained = make_configs(filters={"pen": {}, "pen_after_stain": ["black pen"]})
    assert unstained.sampling.spare_tiles > 0
    with pytest.raises(ValueError, match="sample_then_extract"):
        make_configs(order="extract_then_sample", filters={"mask_background": True})
    with pytest.raises(ValueError, match="spare_tiles"):
        make_configs(sampling={"spare_tiles": 5})
    _, cfg = make_configs(
        sampling={"n_tiles": 40},
        stain=stain,
        filters={"pen": {}, "pen_after_stain": ["black pen"]},
    )
    assert cfg.sampling.spare_tiles == 10  # a quarter of n_tiles, set for you
    assert cfg.sampling.tag.endswith("spare10")


def test_masking_does_not_rename_shared_folders_or_old_run_identities():
    plain = FiltersConfig(pen={})
    assert FiltersConfig(pen={}, mask_background=True).tag == plain.tag
    late = FiltersConfig(pen={}, pen_after_stain=["black pen"])
    assert late.tag != plain.tag  # it removes fewer kinds in the filter step
    assert late.pen_kinds_before_stain == ("blue pen", "green pen", "red pen")

    recorded = plain.model_dump(mode="json")
    for key in ("mask_background", "mask_hole_px", "pen_after_stain", "pen_dilation", "pen_grow", "pen_mask"):
        recorded.pop(key)  # a config recorded before these settings existed
    assert _filters_identity(plain.model_dump(mode="json")) == recorded
    assert (
        _filters_identity(FiltersConfig(mask_background=True).model_dump(mode="json"))
        is not None
    )  # masking alone is a setting that shapes results
    assert "spare_tiles" not in _sampling_identity({"n_tiles": 5, "spare_tiles": 0})


def test_the_filter_step_leaves_the_late_kinds_to_the_extract_step():
    from stamp.preprocessing.steps.filtering import classify

    ink = solid((10, 10, 10))
    assert classify(ink, FiltersConfig(pen={})) == "black pen"
    late = FiltersConfig(pen={}, pen_after_stain=["black pen"])
    assert classify(ink, late) is None
    assert classify(solid((20, 30, 230)), late) == "blue pen"


# --- end to end --------------------------------------------------------------


def test_a_run_with_extract_time_filters_gives_full_bags(
    make_configs, fake_models, reference: Path
):
    stain = {"method": "macenko", "reference": reference}
    sampling = {"n_tiles": 4}  # the test patients have 8 or so tiles: spares exist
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
        "late",
        sampling=sampling,
        stain=stain,
        filters={"pen": {}, "pen_after_stain": ["black pen"], "mask_background": True},
    )
    base_bags = read_folder(layout_for(pre0, base).training_bags)
    bags = read_folder(layout_for(pre, cfg).training_bags)
    assert set(bags) == set(base_bags)
    for key, bag in bags.items():
        # the synthetic slides have no black ink: the sampled tiles are the same
        assert np.array_equal(bag.coords_slide, base_bags[key].coords_slide)
        assert bag.pen_after_stain_removed == 0
        assert bag.sampling.n_spare == 0 and len(bag) == 4
        # background pixels were blacked out, so the features differ
        assert not np.allclose(bag.feats, base_bags[key].feats)
    assert prepare_run(pre, cfg)  # the run folder accepts its own settings again


def test_pen_after_sampling_works_without_stain_normalisation(
    make_configs, fake_models
):
    sampling = {"n_tiles": 4}
    pre0, base = run(
        make_configs, fake_models, "base", sampling=sampling, filters={"pen": {}}
    )
    pre, cfg = run(
        make_configs,
        fake_models,
        "late",
        sampling=sampling,
        filters={"pen": {}, "pen_after_stain": ["black pen"]},
    )
    base_bags = read_folder(layout_for(pre0, base).training_bags)
    for key, bag in read_folder(layout_for(pre, cfg).training_bags).items():
        assert np.array_equal(bag.coords_slide, base_bags[key].coords_slide)
        assert bag.pen_after_stain_removed == 0 and bag.stain is None
        assert len(bag) == 4
