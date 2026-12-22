"""Pixel-level pen masks (`filters.pen_mask`)."""

import numpy as np
from PIL import Image

from stamp.preprocessing.slides.pen_mask import (
    PenMaskRule,
    SlidePenMask,
    black_ink,
    colour_ink_mask,
)
from stamp.preprocessing.steps.extract import ExtractionSettings, prepare_tile

PINK = (225, 160, 200)
PURPLE = (120, 70, 140)


def picture(size: int = 160) -> np.ndarray:
    """Tissue (pink with purple blotches) on glass, with nothing drawn on it."""
    rng = np.random.default_rng(0)
    pic = np.full((size, size, 3), 250, np.uint8)
    pic[20:140, 20:140] = PINK
    blot = rng.random((120, 120)) < 0.2
    pic[20:140, 20:140][blot] = PURPLE
    return pic


def test_a_blue_stroke_is_found_with_its_edge_and_tissue_is_left_alone():
    pic = picture()
    pic[60:68, 25:135] = (30, 60, 200)  # blue ink across the tissue
    ink = colour_ink_mask(pic, dilation_cells=2)
    assert ink[60:68, 40:120].all()
    assert ink[58, 80]  # the dilated edge
    assert not ink[100:140, 20:140].any()  # tissue away from the stroke
    assert not ink[:30].any()


def test_a_red_ring_is_found_and_so_is_what_is_inside_it():
    pic = picture()
    pic[40:44, 40:120] = pic[116:120, 40:120] = (210, 20, 20)
    pic[40:120, 40:44] = pic[40:120, 116:120] = (210, 20, 20)
    ink = colour_ink_mask(pic, dilation_cells=0)
    assert ink[40:44, 50:110].all()
    assert ink[80, 80]  # filled: the ring is one region


def test_a_slide_without_pen_has_no_ink():
    assert not colour_ink_mask(picture(), dilation_cells=4).any()


def test_black_ink_needs_a_big_share_of_dark_grey_pixels():
    rule = PenMaskRule()
    tile = np.full((100, 100, 3), 200, np.uint8)
    tile[:, :20] = 10  # 20% black: folded-tissue territory, left alone
    assert black_ink(tile, rule) is None
    tile[:, :40] = 10  # 40%
    found = black_ink(tile, rule)
    assert found is not None and found[:, :40].all()
    tile[:] = (60, 20, 90)  # dark purple is not black ink
    assert black_ink(tile, rule) is None


def test_slide_mask_cuts_the_right_tile_out():
    mask = np.zeros((42, 42), bool)
    mask[21:, 21:] = True  # the bottom-right tile of a 2 x 2 slide
    slide = SlidePenMask(mask, origin_um=(100.0, 200.0), cells=21, tile_size_um=256.0)
    assert slide.for_tile((356.0, 456.0), 64).all()
    assert not slide.for_tile((100.0, 200.0), 64).any()
    assert not slide.for_tile((9999.0, 9999.0), 64).any()  # off the slide


def settings(**kwargs) -> ExtractionSettings:
    return ExtractionSettings(
        device="cpu", batch_size=1, num_workers=0, pen_mask=PenMaskRule(), **kwargs
    )


def test_ink_pixels_become_zero_and_the_rest_of_the_tile_stays():
    tile = Image.fromarray(picture()[40:104, 40:104].copy())
    ink = np.zeros((64, 64), bool)
    ink[10:20, :] = True
    out, normalised, _ = prepare_tile(tile, None, settings(), ink)
    pixels = np.asarray(out)
    assert (pixels[10:20] == 0).all()
    assert np.array_equal(pixels[30:], np.asarray(tile)[30:])


def test_ink_pixels_do_not_enter_the_stain_estimate():
    seen = []

    def normaliser(tile, valid=None):
        seen.append(valid)
        return tile

    tile = Image.fromarray(picture()[40:104, 40:104].copy())
    ink = np.zeros((64, 64), bool)
    ink[:, :10] = True
    prepare_tile(tile, normaliser, settings(), ink)
    assert seen[0] is not None
    assert not seen[0][:, :10].any() and seen[0][:, 10:].all()
