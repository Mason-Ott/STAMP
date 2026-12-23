"""Tiles larger than 224 px are judged and marked as tiles of 224 px are."""

import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torchstain")

from stamp.preprocessing.extractor import Extractor  # noqa: E402
from stamp.preprocessing.pipeline.config import FiltersConfig  # noqa: E402
from stamp.preprocessing.pipeline.plan import (  # noqa: E402
    _base_tag,
    ModelLoaders,
    _identity,
)
from stamp.preprocessing.pipeline.run import run_pipeline_  # noqa: E402
from stamp.preprocessing.slides.pen_mask import PenMaskRule  # noqa: E402
from stamp.preprocessing.slides.rules_size import (  # noqa: E402
    enlarge,
    rules_copy,
    rules_px,
)
from stamp.preprocessing.slides.tile_cache import read_tile_positions  # noqa: E402
from stamp.preprocessing.stain import Macenko, SlideMacenko  # noqa: E402
from stamp.preprocessing.steps import tile as tile_step  # noqa: E402
from stamp.preprocessing.steps.extract import (  # noqa: E402
    ExtractionSettings,
    prepare_tile,
)
from stamp.preprocessing.steps.models import Lazy  # noqa: E402
from stamp.preprocessing.steps.filtering import (  # noqa: E402
    classify,
    tissue_after_masking,
)

from .fakes import FakeEncoder, MeanStd, to_tensor  # noqa: E402
from .test_stain import EOSIN, HEMATOXYLIN, stained  # noqa: E402


def as_jpg(tile: Image.Image) -> Image.Image:
    file = io.BytesIO()
    tile.save(file, "JPEG")
    return Image.open(file).convert("RGB")


@pytest.fixture
def large() -> Image.Image:
    """448 px: tissue with a black line and red cells, and glass on the right."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 12, (112, 112, 3))
    tissue = np.clip(np.array([200, 120, 170]) + noise, 0, 255).astype(np.uint8)
    a = np.array(Image.fromarray(tissue).resize((448, 448), Image.Resampling.BICUBIC))
    a[60:100, 60:100] = (200, 20, 30)
    a[200:216, :300] = 10
    a[:, 330:] = 245
    return Image.fromarray(a)


def test_small_tiles_are_not_touched():
    for size in (32, 224):
        tile = Image.new("RGB", (size, size))
        assert rules_copy(tile) is tile
        assert rules_px(size) == size
    mask = np.zeros((224, 224), bool)
    assert enlarge(mask, (224, 224)) is mask


def test_the_copy_is_the_tile_a_cache_of_224_px_has(large):
    copy = rules_copy(large)
    assert copy.size == (224, 224)
    small = large.resize((224, 224), Image.Resampling.BICUBIC)
    assert np.array_equal(np.asarray(copy), np.asarray(as_jpg(small)))
    assert np.array_equal(np.asarray(rules_copy(large, saved=False)), np.asarray(small))
    assert rules_copy(copy) is copy


def test_a_mask_is_enlarged_to_the_tile():
    mask = np.zeros((224, 224), bool)
    mask[10, 20] = True
    out = enlarge(mask, (448, 448))
    assert out.shape == (448, 448) and out.dtype == bool
    assert out[20:22, 40:42].all() and out.sum() == 4


def test_decisions_are_those_at_224(large):
    small = rules_copy(large)
    filters = FiltersConfig.model_validate(
        {
            "pen_mask": {"black_lines": True},
            "min_tissue_after_masking": 0.5,
            "tile_quality": {"min_texture": 1.7},
        }
    )
    of_large, of_small = {}, {}
    assert classify(large, filters, of_large) == classify(small, filters, of_small)
    assert of_large == of_small
    assert tissue_after_masking(large, filters) == tissue_after_masking(small, filters)


def test_the_final_tile_is_large_and_has_the_masks_found_at_224(large):
    settings = ExtractionSettings(
        device="cpu",
        batch_size=1,
        num_workers=0,
        pen_mask=PenMaskRule(black_lines=True),
        mask_background=True,
    )
    final, _ = prepare_tile(large, None, settings)
    small, _ = prepare_tile(rules_copy(large), None, settings)
    assert final.size == (448, 448)
    out, raw = np.asarray(final), np.asarray(large)
    white = (np.asarray(small) == 255).all(-1)
    assert white.any() and not white.all()
    masked = enlarge(white, (448, 448))
    assert (out[masked] == 255).all()
    assert np.array_equal(out[~masked], raw[~masked])  # all detail kept


def test_blood_is_found_at_224_and_left_raw_in_the_large_tile(large):
    tissue = np.asarray(stained(HEMATOXYLIN, EOSIN, seed=1)).reshape(-1, 3)
    normaliser = SlideMacenko(
        Macenko(stained(HEMATOXYLIN, EOSIN, seed=0)), tissue, "raw", None, None, 15
    )
    out = np.asarray(normaliser(large))
    assert out.shape == (448, 448, 3)
    raw = np.asarray(large)
    assert np.array_equal(out[66:94, 66:94], raw[66:94, 66:94])
    assert not np.array_equal(out[120:180, 60:100], raw[120:180, 60:100])


def _cache(pre, dataset, tmp_path, px: int):
    pre = pre.model_copy(update={"tile_size_px": px})
    settings = tile_step.TilingSettings.from_config(
        pre,
        cache_dir=tmp_path / "cache",
        drop_edge_tiles=True,
        overview_dir=tmp_path,
    )
    return tile_step.ensure_tile_cache(dataset.wsi_dir / "S3.tiff", settings), settings


def test_the_cache_of_large_tiles(dataset, make_configs, tmp_path):
    pre, _ = make_configs()
    at_224, _ = _cache(pre, dataset, tmp_path, 224)
    at_448, settings = _cache(pre, dataset, tmp_path, 448)
    assert at_224 != at_448

    def names(path):
        return {tuple(p) for p in read_tile_positions(path)}

    assert names(at_448) and names(at_448) == names(at_224)
    with ZipFile(at_224) as small, ZipFile(at_448) as large:
        # Tiles of 224 px keep the caches they have
        assert "rules_px" not in json.loads(small.read("tiler_params.json"))
        assert json.loads(large.read("tiler_params.json"))["rules_px"] == 224
        name = next(n for n in large.namelist() if n.endswith(".jpg"))
        assert Image.open(io.BytesIO(large.read(name))).size == (448, 448)
    written = at_448.stat().st_mtime_ns
    tile_step.ensure_tile_cache(dataset.wsi_dir / "S3.tiff", settings)
    assert at_448.stat().st_mtime_ns == written  # used again
    assert len(list(at_448.parent.iterdir())) == 2  # nothing half written


def test_a_run_with_large_tiles(dataset, make_configs, tmp_path):
    seen = set()

    def transform(image: Image.Image):
        seen.add(image.size)
        return to_tensor(image)

    models = ModelLoaders(
        extractor=Lazy(
            lambda: Extractor(model=MeanStd(), transform=transform, identifier="fake")
        ),
        encoder=Lazy(FakeEncoder),
    )
    pre, cfg = make_configs(
        order="sample_then_extract",
        filters={
            "pen_mask": {"black_lines": True},
            "min_tissue_after_masking": 0.05,
        },
    )
    pre = pre.model_copy(update={"tile_size_px": 448, "cache_dir": tmp_path / "cache"})
    reports = run_pipeline_(pre, cfg, None, models=models)
    assert not any(report.failed for report in reports.values()), reports
    assert seen == {(448, 448)}  # the extractor gets the large tiles


def test_only_large_tiles_change_what_identifies_a_run(make_configs):
    pre, cfg = make_configs()

    def identity(px: int) -> dict:
        new = pre.model_copy(update={"tile_size_px": px})
        return _identity(
            {
                "preprocessing": new.model_dump(mode="json"),
                "pipeline": cfg.model_dump(mode="json"),
            }
        )

    assert "rules_px" not in identity(224)
    assert identity(448)["rules_px"] == 224
    tag = {
        px: _base_tag(pre.model_copy(update={"tile_size_px": px}), cfg).split("_")[-1]
        for px in (112, 224, 448)
    }
    assert tag[112] == tag[224] != tag[448]
