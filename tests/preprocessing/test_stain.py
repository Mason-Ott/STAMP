"""Stain normalisation at extraction time."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torchstain")

from stamp.preprocessing.pipeline.config import StepName  # noqa: E402
from stamp.preprocessing.pipeline.plan import layout_for, prepare_run, run_name  # noqa: E402
from stamp.preprocessing.stain import (  # noqa: E402
    Macenko,
    StainFailure,
    load_normaliser,
)

from .test_pipeline import read_folder, run  # noqa: E402

HEMATOXYLIN = np.array([0.65, 0.70, 0.29])
EOSIN = np.array([0.07, 0.99, 0.11])
OTHER_HEMATOXYLIN = np.array([0.50, 0.55, 0.67])  # a bluer, different stain
OTHER_EOSIN = np.array([0.30, 0.80, 0.52])


def stained(h: np.ndarray, e: np.ndarray, seed: int, size: int = 64) -> Image.Image:
    """A tile made from two stains with random concentrations (Beer-Lambert)."""
    rng = np.random.default_rng(seed)
    concentrations = rng.uniform(0.1, 1.5, size=(size * size, 2))
    density = concentrations @ np.stack([h, e])
    pixels = 240 * np.exp(-density)
    return Image.fromarray(pixels.reshape(size, size, 3).clip(0, 255).astype(np.uint8))


def mean_colour(image: Image.Image) -> np.ndarray:
    return np.asarray(image).reshape(-1, 3).mean(0)


def test_macenko_moves_a_tile_towards_the_reference_colours():
    reference = stained(HEMATOXYLIN, EOSIN, seed=0)
    tile = stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=1)
    result = Macenko(reference)(tile)
    assert result.size == tile.size and result.mode == "RGB"
    before = np.abs(mean_colour(tile) - mean_colour(reference)).sum()
    after = np.abs(mean_colour(result) - mean_colour(reference)).sum()
    assert after < before / 2


def test_a_tile_with_no_stain_is_left_to_the_caller():
    normaliser = Macenko(stained(HEMATOXYLIN, EOSIN, seed=0))
    with pytest.raises(StainFailure):
        normaliser(Image.new("RGB", (64, 64), (250, 250, 250)))


def test_a_reference_without_stain_is_rejected():
    with pytest.raises(ValueError, match="almost no stained pixels"):
        Macenko(Image.new("RGB", (64, 64), (250, 250, 250)))


def test_the_normaliser_is_fit_once_per_reference(tmp_path: Path):
    path = tmp_path / "ref.png"
    stained(HEMATOXYLIN, EOSIN, seed=0).save(path)
    assert load_normaliser("macenko", path) is load_normaliser("macenko", path)


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    path = tmp_path / "reference.png"
    stained(HEMATOXYLIN, EOSIN, seed=0).save(path)
    return path


def test_stain_normalisation_is_off_by_default(make_configs):
    pre, cfg = make_configs()
    assert not cfg.stain.enabled
    assert run_name(pre, cfg) == f"{pre.extractor}-{cfg.sampling.tag}"


def test_stain_settings_are_validated(make_configs, reference: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="stain.reference is needed"):
        make_configs(stain={"method": "macenko"})
    with pytest.raises(ValueError, match="not a file"):
        make_configs(stain={"method": "macenko", "reference": tmp_path / "no.png"})
    with pytest.raises(ValueError, match="sample_then_extract"):
        make_configs(
            order="extract_then_sample",
            stain={"method": "macenko", "reference": reference},
        )


def test_features_are_extracted_from_normalised_tiles(
    make_configs, fake_models, reference: Path
):
    sampling = {"n_tiles": 20}
    pre, plain = run(make_configs, fake_models, "plain", sampling=sampling)
    pre_s, stain = run(
        make_configs,
        fake_models,
        "stain",
        sampling=sampling,
        stain={"method": "macenko", "reference": reference},
    )
    plain_bags = read_folder(layout_for(pre, plain).training_bags)
    stain_bags = read_folder(layout_for(pre_s, stain).training_bags)

    assert run_name(pre_s, stain).endswith("-macenko")
    # sampling happens before normalisation, so the same tiles are extracted
    for key, bag in stain_bags.items():
        assert np.array_equal(bag.coords_slide, plain_bags[key].coords_slide)
        assert bag.stain == "macenko" and plain_bags[key].stain is None
        assert 0 <= bag.stain_failed <= int(bag.mask.sum())
    # ... but with other colours, unless every tile had to stay raw
    changed = [
        not np.allclose(bag.feats, plain_bags[key].feats)
        for key, bag in stain_bags.items()
        if bag.stain_failed < int(bag.mask.sum())
    ]
    assert changed and all(changed)


def test_a_tile_that_cannot_be_normalised_is_used_raw_and_counted(
    make_configs, fake_models, reference: Path, monkeypatch
):
    from stamp.preprocessing.steps import extract

    class AlwaysFails:
        def __call__(self, tile):
            raise StainFailure("test")

    monkeypatch.setattr(extract, "load_normaliser", lambda *_: AlwaysFails())
    sampling = {"n_tiles": 20}
    pre, plain = run(make_configs, fake_models, "plain", sampling=sampling)
    pre_s, stain = run(
        make_configs,
        fake_models,
        "stain",
        sampling=sampling,
        stain={"method": "macenko", "reference": reference},
    )
    plain_bags = read_folder(layout_for(pre, plain).training_bags)
    for key, bag in read_folder(layout_for(pre_s, stain).training_bags).items():
        assert np.array_equal(bag.feats, plain_bags[key].feats)
        assert bag.stain_failed == len(bag.distinct_tiles()[0])


def test_a_run_folder_rejects_another_stain_method_or_reference(
    make_configs, reference: Path, tmp_path: Path
):
    pre, cfg = make_configs(
        "s", run="r", stain={"method": "macenko", "reference": reference}
    )
    prepare_run(pre, cfg)
    other = tmp_path / "other.png"
    stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=3).save(other)
    pre, changed = make_configs(
        "s", run="r", stain={"method": "macenko", "reference": other}
    )
    with pytest.raises(ValueError, match="stain"):
        prepare_run(pre, changed)
    pre, off = make_configs("s", run="r")
    with pytest.raises(ValueError, match="stain"):
        prepare_run(pre, off)


def test_the_extract_step_is_the_only_one_that_normalises(make_configs, reference):
    _, cfg = make_configs(stain={"method": "macenko", "reference": reference})
    assert StepName.EXTRACT in cfg.default_steps()
    assert StepName.EXTRACT_SLIDES not in cfg.default_steps()


def test_reinhard_moves_a_tile_towards_the_reference_colours():
    from stamp.preprocessing.stain import Reinhard

    reference = stained(HEMATOXYLIN, EOSIN, seed=0)
    tile = stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=1)
    result = Reinhard(reference)(tile)
    assert result.size == tile.size and result.mode == "RGB"
    before = np.abs(mean_colour(tile) - mean_colour(reference)).sum()
    after = np.abs(mean_colour(result) - mean_colour(reference)).sum()
    assert after < before / 2
    wide = tile.crop((0, 0, 64, 40))  # not square: the layout must survive
    assert Reinhard(reference)(wide).size == wide.size


def test_reinhard_leaves_a_flat_tile_to_the_caller():
    from stamp.preprocessing.stain import Reinhard

    normaliser = Reinhard(stained(HEMATOXYLIN, EOSIN, seed=0))
    with pytest.raises(StainFailure):
        normaliser(Image.new("RGB", (64, 64), (200, 120, 160)))


def test_reinhard_runs_through_the_pipeline_and_names_the_run(
    make_configs, fake_models, reference: Path
):
    pre, cfg = run(
        make_configs,
        fake_models,
        "reinhard",
        sampling={"n_tiles": 20},
        stain={"method": "reinhard", "reference": reference},
    )
    assert run_name(pre, cfg).endswith("-reinhard")
    bags = read_folder(layout_for(pre, cfg).training_bags)
    assert bags and all(bag.stain == "reinhard" for bag in bags.values())


def tissue_with_glass(glass_share: float, seed: int = 1) -> tuple[Image.Image, np.ndarray]:
    """A stained tile whose left `glass_share` of columns is glass, and its valid mask."""
    tile = np.asarray(stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=seed)).copy()
    cut = int(tile.shape[1] * glass_share)
    tile[:, :cut] = 252
    valid = np.ones(tile.shape[:2], bool)
    valid[:, :cut] = False
    return Image.fromarray(tile), valid


def test_masked_pixels_do_not_change_how_the_tissue_is_normalised():
    normaliser = Macenko(stained(HEMATOXYLIN, EOSIN, seed=0))
    tile, valid = tissue_with_glass(0.5)
    with_glass = np.asarray(normaliser(tile, valid))[valid]
    # the same tissue pixels with the glass cut away entirely
    tissue_only = Image.fromarray(np.asarray(tile)[valid][:, None, :], mode="RGB")
    alone = np.asarray(normaliser(tissue_only)).reshape(-1, 3)
    assert np.array_equal(with_glass, alone)


def test_whatever_fills_the_masked_pixels_is_ignored():
    normaliser = Macenko(stained(HEMATOXYLIN, EOSIN, seed=0))
    tile, valid = tissue_with_glass(0.4)
    pixels = np.asarray(tile).copy()
    pixels[~valid] = 0  # black, as the masked pixels end up
    outputs = [
        np.asarray(normaliser(Image.fromarray(p), valid))[valid]
        for p in (np.asarray(tile), pixels)
    ]
    assert np.array_equal(outputs[0], outputs[1])


def test_without_a_mask_the_glass_does_shift_the_stain_estimate():
    """The reason for the mask: glass pixels pull the concentration percentiles."""
    normaliser = Macenko(stained(HEMATOXYLIN, EOSIN, seed=0))
    tile, valid = tissue_with_glass(0.5)
    unmasked = np.asarray(normaliser(tile))[valid]
    masked = np.asarray(normaliser(tile, valid))[valid]
    assert not np.array_equal(unmasked, masked)


def test_the_reference_fit_ignores_its_glass_too(tmp_path: Path):
    reference, valid = tissue_with_glass(0.5, seed=0)
    reference = Image.fromarray(
        np.where(valid[..., None], np.asarray(stained(HEMATOXYLIN, EOSIN, 0)), 252).astype(np.uint8)
    )
    path = tmp_path / "ref.png"
    reference.save(path)
    tile = stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=2)
    masked = load_normaliser("macenko", path, (220, 200))(tile)
    plain = load_normaliser("macenko", path)(tile)
    assert not np.array_equal(np.asarray(masked), np.asarray(plain))
    # equal to fitting on the tissue half alone
    tissue = Image.fromarray(np.asarray(reference)[:, 32:])
    assert np.array_equal(np.asarray(masked), np.asarray(Macenko(tissue)(tile)))


def test_saved_reference_replaces_the_image(tmp_path, monkeypatch) -> None:
    """The saved numbers give the same tiles as the image, but not if approximate."""
    from stamp.preprocessing import stain

    rng = np.random.default_rng(0)
    amounts = rng.uniform(0, 2, (2, 64 * 64))
    vectors = np.array([[0.56, 0.22], [0.72, 0.88], [0.41, 0.42]])
    pixels = 240 * np.exp(-(vectors @ amounts)).T.reshape(64, 64, 3)
    image = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
    tile = Image.fromarray((pixels * [0.9, 1.0, 0.8]).clip(0, 255).astype(np.uint8))
    monkeypatch.setattr(stain, "SAVED_REFERENCES", tmp_path)
    missing = tmp_path / "elsewhere" / "ref.png"
    fitted = stain.Macenko(image)

    fitted.save(tmp_path / "ref.json", source="ref.png", exact=False)
    assert stain.find_reference(missing) == missing
    assert stain.find_reference(missing, allow_approximate=True).suffix == ".json"

    fitted.save(tmp_path / "ref.json", source="ref.png", exact=True)
    loaded = load_normaliser("macenko", missing)
    np.testing.assert_array_equal(np.asarray(loaded(tile)), np.asarray(fitted(tile)))
    with pytest.raises(ValueError, match="use the image"):
        load_normaliser("macenko", missing, (220, 200))
