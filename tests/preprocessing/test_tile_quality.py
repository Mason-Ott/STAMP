"""Tile-quality rules: artefact tiles are named by one measurement, normal tissue stays."""

import numpy as np
import pytest
from PIL import Image

from stamp.preprocessing.pipeline.config import FiltersConfig
from stamp.preprocessing.pipeline.plan import _filters_identity
from stamp.preprocessing.slides import tile_quality as tq
from stamp.preprocessing.slides.pen_mask import PenMaskRule
from stamp.preprocessing.steps.filtering import classify
from stamp.preprocessing.steps.extract import ExtractionSettings, prepare_tile


def tissue(seed=0, size=224):
    """Pink background with purple blobs and fine noise: stands in for in-focus tissue."""
    rng = np.random.default_rng(seed)
    a = np.zeros((size, size, 3), np.float32)
    a[:] = (225, 150, 190)
    for _ in range(60):
        y, x, r = rng.integers(0, size, 2).tolist() + [int(rng.integers(5, 14))]
        yy, xx = np.ogrid[:size, :size]
        a[(yy - y) ** 2 + (xx - x) ** 2 < r * r] = (110, 60, 150)
    a += rng.normal(0, 14, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


RULE = tq.TileQualityRule()


def test_normal_tissue_stays():
    assert tq.reason(tq.measure(tissue()), RULE) is None


def test_flat_pink_fluid_is_flat():
    flat = Image.fromarray(np.full((224, 224, 3), (230, 170, 200), np.uint8))
    assert tq.reason(tq.measure(flat), RULE) in (
        tq.BLUR,
        tq.FLAT,
    )  # no detail at all also reads as blurred
    assert tq.reason(tq.measure(flat), tq.TileQualityRule(min_texture=None)) == tq.FLAT


def test_dark_wash():
    dark = Image.fromarray(
        (np.asarray(tissue()).astype(np.float32) * 0.55).astype(np.uint8)
    )
    assert tq.reason(tq.measure(dark), RULE) == tq.DARK


def test_black_line_and_black_share():
    a = np.asarray(tissue()).copy()
    a[100:102, 20:60] = (20, 20, 20)  # a 40 px fibre, 80 px in all
    assert (
        tq.reason(tq.measure(Image.fromarray(a)), RULE) == tq.LINE
    )  # black share 0.16 %, under max_black
    a[:, :40] = (10, 10, 10)
    assert tq.reason(tq.measure(Image.fromarray(a)), RULE) == tq.BLACK


def test_rules_can_be_switched_off():
    flat = Image.fromarray(np.full((224, 224, 3), (230, 170, 200), np.uint8))
    assert (
        tq.reason(tq.measure(flat), tq.TileQualityRule(max_flat=None, min_texture=None))
        is None
    )


def test_blue_teal_ink_is_found_and_heavy_ink_is_dropped():
    a = np.asarray(tissue()).copy()
    a[20:60, 20:60] = (30, 150, 170)  # teal patch
    ink = tq.blue_teal_ink(a)
    assert ink[30:50, 30:50].all() and ink.mean() < 0.2
    assert (
        tq.reason(tq.measure(Image.fromarray(a)), RULE) is None
    )  # a patch is whitened, not dropped
    a[:, :120] = (30, 150, 170)
    assert tq.reason(tq.measure(Image.fromarray(a)), RULE) == tq.BLUE_INK


def test_classify_uses_the_rules_after_he_fraction_and_fills_measures():
    filters = FiltersConfig(min_he_fraction=0.2, tile_quality={})
    measures: dict = {}
    assert classify(tissue(), filters, measures) is None
    assert measures["he_fraction"] > 0.2 and "texture" in measures
    glass = Image.fromarray(np.full((224, 224, 3), 245, np.uint8))
    assert classify(glass, filters) == "low H&E colour"


def test_blue_teal_pen_mask_whitens_ink_in_prepare_tile():
    a = np.asarray(tissue()).copy()
    a[20:60, 20:60] = (30, 150, 170)
    settings = ExtractionSettings(
        device="cpu",
        batch_size=1,
        num_workers=0,
        pen_mask=PenMaskRule(colour=False, blue_teal=True),
    )
    out, _ = prepare_tile(Image.fromarray(a), None, settings)
    assert (np.asarray(out)[30:50, 30:50] == 255).all()
    off = ExtractionSettings(
        device="cpu", batch_size=1, num_workers=0, pen_mask=PenMaskRule(colour=False)
    )
    assert not (
        np.asarray(prepare_tile(Image.fromarray(a), None, off)[0])[30:50, 30:50] == 255
    ).all()


def test_white_share():
    a = np.full((10, 10, 3), 250, np.uint8)
    a[:5] = (100, 50, 100)
    assert tq.white_share(a) == pytest.approx(0.5)


def test_new_settings_leave_old_run_identities_alone():
    old = {
        "pen": None,
        "min_tissue": None,
        "min_he_fraction": 0.1,
        "pen_mask": {"colour": True},
    }
    assert "tile_quality" not in _filters_identity(
        old
    ) and "max_white" not in _filters_identity(old)
    new = FiltersConfig(min_he_fraction=0.1, tile_quality={}).model_dump()
    assert _filters_identity(new)["tile_quality"]["max_black"] == 0.005
    recorded = FiltersConfig(min_he_fraction=0.1, pen_mask={}).model_dump()
    assert "blue_teal" not in _filters_identity(recorded)["pen_mask"]


def test_max_white_turns_white_tiles_into_padding_rows(make_configs, fake_models):
    from .test_pipeline import read_folder, run
    from stamp.preprocessing.pipeline.plan import layout_for, prepare_run

    pre0, base = run(
        make_configs,
        fake_models,
        "keepall",
        sampling={"enabled": False},
        filters={"max_white": 1.0},
    )
    pre, cfg = run(
        make_configs,
        fake_models,
        "dropall",
        sampling={"enabled": False},
        filters={"max_white": 0.6},
    )
    kept = read_folder(layout_for(pre0, base).training_bags)
    dropped = read_folder(layout_for(pre, cfg).training_bags)
    assert set(kept) == set(dropped)
    for key, bag in dropped.items():
        assert len(bag) == len(kept[key])  # rows stay, so bags keep their size
        assert bag.mask.any()
        assert not bag.feats[~bag.mask].any()  # dropped rows have zero features
    n_dropped = sum(int((~bag.mask).sum()) for bag in dropped.values())
    assert n_dropped > 0 and all(bag.mask.all() for bag in kept.values())
    assert prepare_run(pre, cfg)


def test_a_bag_with_only_white_tiles_is_an_error(monkeypatch):
    from types import SimpleNamespace

    from stamp.preprocessing.data.bags import Bag, SlideInfo
    from stamp.preprocessing.steps import extract

    monkeypatch.setattr(
        extract,
        "_run_model",
        lambda *_: (np.ones((2, 3), np.float16), 0, np.array([True, True])),
    )
    info = SlideInfo("s", "s.svs", 0.5, 9000, 9000, "cache.zip", n_tiles=2)
    coords = np.array([[0.0, 0.0], [256.0, 0.0]])
    bag = Bag.for_slide(info, coords, tile_size_um=256.0, tile_size_px=224)
    settings = ExtractionSettings(
        device="cpu", batch_size=1, num_workers=0, max_white=0.9
    )
    with pytest.raises(ValueError, match="every tile"):
        extract.extract_features(bag, SimpleNamespace(identifier="x"), settings)


def test_dropped_tiles_never_reach_training_or_the_slide_encoders(tmp_path):
    import h5py
    import torch

    from stamp.encoding.encoder import Encoder
    from stamp.modeling.data import BagDataset

    path = tmp_path / "bag.h5"
    with h5py.File(path, "w") as f:
        f["feats"] = np.array([[1.0, 1], [0, 0], [3, 3]], np.float32)
        f["coords"] = np.array([[0.0, 0], [256, 0], [512, 0]])
        f["mask"] = np.array([True, False, True])
        f.attrs.update(
            extractor="conch1_5", unit="um", tile_size_um=256.0, tile_size_px=224
        )
    dataset = BagDataset(
        bags=[[path]],
        bag_size=None,
        ground_truths=torch.tensor([[1]]),
        transform=None,
    )
    feats, coords, n, _ = dataset[0]
    assert feats[:, 0].tolist() == [1, 3] and coords[:, 0].tolist() == [0, 512]
    assert n == 2

    class Reader:
        precision = torch.float32

    feats, info, _ = Encoder._read_h5(Reader(), str(path))
    assert feats[:, 0].tolist() == [1, 3] and info.coords_um[:, 0].tolist() == [0, 512]


def test_the_tile_table_has_the_final_reasons(monkeypatch):
    from stamp.preprocessing.data.bags import Bag, SlideInfo
    from stamp.preprocessing.steps import filtering

    ink = Image.fromarray(np.full((64, 64, 3), (20, 30, 230), np.uint8))
    clean = tissue(size=64)

    class Reader:
        def read(self, _, position):
            return ink if position[0] == 0 else clean

        def close(self):
            pass

    monkeypatch.setattr(filtering, "TileReader", Reader)
    info = SlideInfo("s", "s.svs", 0.5, 9000, 9000, "cache.zip", n_tiles=4)
    coords = np.array([[i * 256.0, 0.0] for i in range(4)])
    bag = Bag.for_slide(info, coords, tile_size_um=256.0, tile_size_px=64)
    table: list = []
    kept, _ = filtering.filter_bag(bag, FiltersConfig(pen={}, pen_dilation=1), table)
    assert [row["reason"] for row in table] == ["blue pen", "pen dilation", "", ""]
    assert len(kept) == 2
