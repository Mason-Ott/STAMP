"""What is not tissue is masked, and a tile is dropped only if too little tissue is left."""

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from stamp.preprocessing.pipeline.config import FiltersConfig
from stamp.preprocessing.pipeline.plan import _filters_identity
from stamp.preprocessing.slides.pen_mask import PenMaskRule, black_lines, ink_mask
from stamp.preprocessing.steps.extract import ExtractionSettings, prepare_tile
from stamp.preprocessing.steps.filtering import (
    TOO_LITTLE_TISSUE,
    classify,
    tissue_after_masking,
)

from .test_tile_quality import tissue

MASKING = PenMaskRule(black_lines=True)


def with_fibre(shade=20):
    a = np.asarray(tissue()).copy()
    a[100:106, 20:200] = shade
    return a


def test_a_fibre_is_masked_and_little_else():
    found = black_lines(with_fibre())
    fibre = np.zeros(found.shape, bool)
    fibre[100:106, 20:200] = True
    assert found[fibre].mean() > 0.95
    assert not found[~ndimage.binary_dilation(fibre, iterations=5)].any()


def test_dark_purple_and_short_specks_are_not_fibres():
    a = np.asarray(tissue()).copy()
    a[100:106, 20:200] = (60, 25, 75)  # as dark as a fibre, but purple
    a[30:35, 30:35] = 20
    assert not black_lines(a).any()


def test_fibres_are_masked_only_when_asked():
    a = with_fibre()
    assert not ink_mask(a, PenMaskRule()).any()
    assert ink_mask(a, MASKING).any()
    settings = ExtractionSettings(
        device="cpu", batch_size=1, num_workers=0, pen_mask=MASKING
    )
    final, _ = prepare_tile(Image.fromarray(a), None, settings)
    assert (np.asarray(final)[101:105, 30:190] == 255).all()


@pytest.mark.parametrize(("glass_px", "reason"), [(90, None), (110, TOO_LITTLE_TISSUE)])
def test_tiles_need_enough_tissue(glass_px, reason):
    a = np.asarray(tissue()).copy()
    a[:, :glass_px] = 245  # 90 px of glass leaves 60% tissue, 110 px 51%
    filters = FiltersConfig(min_tissue_after_masking=0.55)
    measures = {}
    assert classify(Image.fromarray(a), filters, measures) == reason
    assert measures["tissue"] == pytest.approx(1 - glass_px / 224, abs=0.01)


def test_masked_pixels_are_not_tissue():
    a = np.asarray(tissue()).copy()
    a[:, :90] = 245
    tile = Image.fromarray(a)
    ink = np.zeros((224, 224), bool)
    ink[:40] = True
    filters = FiltersConfig(min_tissue_after_masking=0.55, pen_mask=MASKING)
    assert classify(tile, filters) is None
    assert classify(tile, filters, slide_ink=ink) == TOO_LITTLE_TISSUE
    assert tissue_after_masking(tile, filters, ink) < 0.55


def test_old_tags_and_identities_do_not_change():
    # the tag names the shared folders of runs that already exist
    assert FiltersConfig(min_he_fraction=0.2, tile_quality={}).tag == "f83c0cb"
    old = FiltersConfig(min_he_fraction=0.2, pen_mask={}).model_dump()
    assert "min_tissue_after_masking" not in _filters_identity(old)
    assert "black_lines" not in _filters_identity(old)["pen_mask"]


def test_the_masks_are_part_of_the_tag_only_when_they_decide():
    def tag(**settings):
        return FiltersConfig(**settings).tag

    assert tag(min_he_fraction=0.2) == tag(min_he_fraction=0.2, pen_mask=MASKING)
    assert tag(min_tissue_after_masking=0.55) != tag(
        min_tissue_after_masking=0.55, pen_mask=MASKING
    )
    alone = FiltersConfig(min_tissue_after_masking=0.55).model_dump()
    assert _filters_identity(alone)["min_tissue_after_masking"] == 0.55
