"""The brightness filter judges every tile by its own pixels."""

import numpy as np
import pytest
from openslide import ImageSlide
from PIL import Image

from stamp.preprocessing.config import PreprocessingConfig
from stamp.preprocessing.pipeline.config import PipelineConfig
from stamp.preprocessing.pipeline.plan import _identity, layout_for, run_config
from stamp.preprocessing.tiling import _foreground_coords, _tile_brightness

TILE = 64


def slide(width: int, height: int, dark: list[tuple[int, int]]) -> ImageSlide:
    """White, with the tiles at `dark` (column, row) filled with tissue colour."""
    pixels = np.full((height, width, 3), 255, np.uint8)
    for column, row in dark:
        pixels[row * TILE : (row + 1) * TILE, column * TILE : (column + 1) * TILE] = (
            150,
            80,
            130,
        )
    return ImageSlide(Image.fromarray(pixels))


# a hair over a whole number of tiles is what shifted the old grid most
@pytest.mark.parametrize("size", [(40 * TILE + 2, 20 * TILE + 2), (2560, 1280), (2600, 1300)])
@pytest.mark.parametrize("dark", [[(0, 0)], [(38, 18)], [(39, 19)], [(5, 17), (37, 2)]])
def test_exactly_the_dark_tiles_are_foreground(size, dark):
    found = {
        (c.x // TILE, c.y // TILE)
        for c in _foreground_coords(slide(*size, dark), TILE, 200)
    }
    # a sliver of a tile at the slide's edge shares its thumbnail pixels with the
    # tile next to it, so it may come along
    whole = {(x, y) for x, y in found if x < size[0] // TILE and y < size[1] // TILE}
    assert whole == set(dark)


def test_a_supertile_is_kept_for_one_dark_tile():
    one_of_16 = slide(8 * TILE, 8 * TILE, [(5, 6)])
    found = _foreground_coords(one_of_16, 4 * TILE, 200, tiles_per_side=4)
    assert [(c.x, c.y) for c in found] == [(4 * TILE, 4 * TILE)]


def test_brightness_is_the_mean_of_the_tile():
    rng = np.random.default_rng(0)
    levels = rng.integers(0, 255, (21, 41), dtype=np.uint8)
    pixels = np.kron(levels, np.ones((TILE, TILE), np.uint8))[: 20 * TILE + 9, : 40 * TILE + 30]
    measured = _tile_brightness(ImageSlide(Image.fromarray(pixels).convert("RGB")), TILE)
    assert measured.shape == levels.shape
    # whole tiles; the thumbnail's own smoothing blurs their borders a little
    error = np.abs(measured[:-1, :-1] - levels[:-1, :-1].astype(float))
    assert error.max() < 26 and error.mean() < 10  # neighbours differ by 87


def test_no_cutoff_keeps_every_tile():
    found = list(_foreground_coords(slide(130, 70, []), TILE, None))
    assert len(found) == 3 * 2


def test_results_of_the_old_filter_are_not_reused(tmp_path):
    pre = PreprocessingConfig(output_dir=tmp_path, wsi_dir=tmp_path, extractor="uni")
    cfg = PipelineConfig(experiment="e", clinical_table=tmp_path / "c.csv")
    new = run_config(pre, cfg)
    old = {**new, "preprocessing": dict(new["preprocessing"])}
    del old["preprocessing"]["tiling_version"]
    assert _identity(old)["tiling_version"] == 1 != _identity(new)["tiling_version"]
    # was 256um_224px_<digest of the settings only>
    from stamp.preprocessing.pipeline.plan import _digest

    before = _digest(pre.brightness_cutoff, pre.canny_cutoff, cfg.drop_edge_tiles)
    assert before not in str(layout_for(pre, cfg).tile_overviews)
