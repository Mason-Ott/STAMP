"""The tile cache key includes canny_cutoff."""

from pathlib import Path

from stamp.preprocessing.data.bags import read_bag
from stamp.preprocessing.pipeline.config import StepName
from stamp.preprocessing.pipeline.plan import layout_for
from stamp.preprocessing.pipeline.run import run_pipeline_
from stamp.preprocessing.slides.tile_cache import cache_file_for


def cache_file(pre, slide: Path) -> Path:
    return cache_file_for(
        slide,
        cache_dir=pre.cache_dir,
        cache_tiles_ext=pre.cache_tiles_ext,
        tile_size_um=pre.tile_size_um,
        tile_size_px=pre.tile_size_px,
        brightness_cutoff=pre.brightness_cutoff,
        canny_cutoff=pre.canny_cutoff,
    )


def test_canny_cutoff_is_part_of_the_cache_key(make_configs, dataset):
    slide = next(dataset.wsi_dir.glob("*.tiff"))
    default = cache_file(make_configs("a")[0], slide)
    for canny in (0.1, None):
        pre, _ = make_configs("b")
        pre = pre.model_copy(update={"canny_cutoff": canny})
        assert cache_file(pre, slide) != default


def test_a_different_canny_cutoff_gets_its_own_cache(make_configs, fake_models):
    pre, cfg = make_configs("strict")
    pre = pre.model_copy(update={"canny_cutoff": 0.2})
    run_pipeline_(pre, cfg, [StepName.TILE], models=fake_models)

    default_pre, default_cfg = make_configs("default")
    run_pipeline_(default_pre, default_cfg, [StepName.TILE], models=fake_models)

    def total_tiles(p, c) -> int:
        folder = layout_for(p, c).stage(StepName.TILE).folder
        return sum(len(read_bag(path)) for path in folder.glob("*.h5"))

    assert total_tiles(pre, cfg) < total_tiles(default_pre, default_cfg)
