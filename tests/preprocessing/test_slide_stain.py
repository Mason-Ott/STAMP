"""Slide-level stain estimation, red blood cell handling and the colour-content filter."""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torchstain")

from stamp.preprocessing.pipeline.config import FiltersConfig, StainConfig  # noqa: E402
from stamp.preprocessing.pipeline.plan import _stain_identity  # noqa: E402
from stamp.preprocessing.slides.filters import he_fraction, rbc_pixels  # noqa: E402
from stamp.preprocessing.stain import (  # noqa: E402
    Macenko,
    RbcColour,
    SlideMacenko,
    collect_slide_pixels,
)
from stamp.preprocessing.steps.filtering import LOW_COLOUR, classify  # noqa: E402

from .test_stain import EOSIN, HEMATOXYLIN, OTHER_EOSIN, OTHER_HEMATOXYLIN, stained  # noqa: E402


def solid(colour, size=64):
    return Image.new("RGB", (size, size), colour)


def test_he_fraction_separates_tissue_from_grey_blue_and_glass():
    assert he_fraction(solid((200, 90, 160))) > 0.95  # pink
    assert he_fraction(solid((90, 60, 150))) > 0.95  # purple
    assert he_fraction(solid((120, 120, 120))) == 0  # grey
    assert he_fraction(solid((20, 30, 150))) == 0  # blue
    assert he_fraction(solid((245, 245, 245))) == 0  # glass


def test_min_he_fraction_removes_black_and_white_and_blue_tiles():
    filters = FiltersConfig(min_he_fraction=0.1)
    assert classify(solid((120, 120, 120)), filters) == LOW_COLOUR
    assert classify(solid((20, 30, 150)), filters) == LOW_COLOUR
    assert classify(solid((200, 90, 160)), filters) is None
    assert FiltersConfig(min_he_fraction=0.1).enabled
    assert FiltersConfig().tag is None
    # a setting that is off must not rename old folders
    assert FiltersConfig(pen={}).tag == FiltersConfig(pen={}, min_he_fraction=None).tag


def test_rbc_pixels_find_saturated_red_but_not_pink_or_purple():
    assert rbc_pixels(solid((190, 30, 30))).mean() > 0.95
    assert rbc_pixels(solid((220, 130, 170))).mean() == 0  # eosin pink
    assert rbc_pixels(solid((90, 60, 150))).mean() == 0  # haematoxylin purple


def test_rbc_min_px_drops_small_spots_but_keeps_whole_cells():
    tile = np.array(solid((220, 130, 170)))
    tile[10:12, 10:13] = (190, 30, 30)  # 6 px
    tile[40:46, 40:46] = (190, 30, 30)  # 36 px
    assert rbc_pixels(tile).sum() == 42
    kept = rbc_pixels(tile, 15)
    assert kept.sum() == 36 and kept[40:46, 40:46].all()
    assert rbc_pixels(tile, 36).sum() == 36
    assert rbc_pixels(tile, 37).sum() == 0


def test_rbc_min_px_only_counts_as_a_change_when_set():
    base = {"method": "macenko", "reference": "r", "scope": "slide", "rbc": "raw"}
    old = _stain_identity(base, None)
    assert _stain_identity({**base, "rbc_min_px": 0}, None) == old
    assert _stain_identity({**base, "rbc_min_px": 15}, None) != old


def test_rbc_fill_px_fills_gaps_between_cells_but_not_wider_ones():
    tile = np.array(solid((220, 130, 170)))
    for x in (10, 18, 26):  # cells of 6 x 6 px, 2 px apart
        tile[10:16, x:x + 6] = (190, 30, 30)
    tile[10:16, 60:66] = (190, 30, 30)  # 28 px further on
    plain = rbc_pixels(tile, 15)
    filled = rbc_pixels(tile, 15, fill_px=5)
    assert (filled >= plain).all()  # nothing found is lost
    # the gaps between the packed cells are filled, but for a notch at the outer edge
    assert filled[11:15, 10:32].all()
    assert not filled[10:16, 40:58].any()  # the wide gap is not
    assert not filled[:5].any() and not filled[20:].any()  # it doesn't spread outwards
    assert (rbc_pixels(tile, 15, fill_px=0) == plain).all()
    # a cell at the edge of the tile stays whole
    edge = np.array(solid((220, 130, 170)))
    edge[0:6, 0:6] = (190, 30, 30)
    assert rbc_pixels(edge, 15, fill_px=5)[0:6, 0:6].all()


def test_rbc_fill_px_only_counts_as_a_change_when_set():
    base = {"method": "macenko", "reference": "r", "scope": "slide", "rbc": "raw"}
    old = _stain_identity(base, None)
    assert _stain_identity({**base, "rbc_fill_px": 0}, None) == old
    assert _stain_identity({**base, "rbc_fill_px": 5}, None) != old


def slide_fit(rbc, with_blood=True):
    tiles = [(np.asarray(stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=s)), np.zeros((64, 64), bool)) for s in range(6)]
    if with_blood:
        blood = np.asarray(solid((190, 30, 30))).copy()
        tiles.append((blood, np.zeros((64, 64), bool)))
    tissue, blood = collect_slide_pixels(iter(tiles), rbc)
    return SlideMacenko(Macenko(stained(HEMATOXYLIN, EOSIN, seed=0)), tissue, rbc, blood, None), blood


def test_slide_stain_is_the_same_for_every_tile_and_pulls_tiles_to_the_reference():
    normaliser, _ = slide_fit("include", with_blood=False)
    tile = stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=9)
    reference = stained(HEMATOXYLIN, EOSIN, seed=0)
    out = np.asarray(normaliser(tile)).reshape(-1, 3).mean(0)
    before = np.abs(np.asarray(tile).reshape(-1, 3).mean(0) - np.asarray(reference).reshape(-1, 3).mean(0)).sum()
    assert np.abs(out - np.asarray(reference).reshape(-1, 3).mean(0)).sum() < before / 2
    # a tile of one colour is not stretched onto the reference's two stains
    flat = solid((210, 120, 160))
    assert np.abs(np.asarray(normaliser(flat)).astype(int) - np.asarray(flat).astype(int)).mean() < 60


def test_rbc_raw_leaves_blood_pixels_exactly_and_still_recolours_tissue():
    normaliser, _ = slide_fit("raw")
    tile = np.asarray(stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=3)).copy()
    tile[:20] = (190, 30, 30)
    out = np.asarray(normaliser(Image.fromarray(tile)))
    assert (out[:20] == tile[:20]).all()
    assert (out[30:] != tile[30:]).any()


def test_rbc_normalise_maps_blood_to_the_target_colour():
    reference = np.asarray(solid((170, 40, 50))).copy()
    target = RbcColour.from_image(Image.fromarray(reference))
    tissue, blood = collect_slide_pixels(
        iter([(np.asarray(stained(OTHER_HEMATOXYLIN, OTHER_EOSIN, seed=s)), np.zeros((64, 64), bool)) for s in range(4)]
             + [(np.asarray(solid((200, 20, 20))), np.zeros((64, 64), bool))] * 2),
        "normalise",
    )
    normaliser = SlideMacenko(Macenko(stained(HEMATOXYLIN, EOSIN, seed=0)), tissue, "normalise", blood, target)
    out = np.asarray(normaliser(solid((200, 20, 20)))).reshape(-1, 3).mean(0)
    assert np.abs(out - (170, 40, 50)).max() < 15


def test_stain_config_validation():
    with pytest.raises(ValueError, match="macenko"):
        StainConfig(method="reinhard", reference=__file__, scope="slide")
    with pytest.raises(ValueError, match="scope: slide"):
        StainConfig(method="macenko", reference=__file__, rbc="raw")


def test_slide_stain_is_macenko_with_the_slides_own_stain():
    import torch

    normaliser, _ = slide_fit("include")
    tile = stained(HEMATOXYLIN, EOSIN, seed=5)
    od = -torch.log((torch.from_numpy(np.array(tile)).reshape(-1, 3).float() + 1) / 240)
    stains = torch.linalg.lstsq(normaliser.stain_vectors, od.T)[0]
    reference = normaliser._reference
    stains *= (reference.maxCRef / normaliser.max_concentration)[:, None]
    expected = (240 * torch.exp(-reference.HERef @ stains)).clamp(0, 255).T.numpy()
    result = np.asarray(normaliser(tile)).reshape(-1, 3)
    assert np.abs(result - expected).max() <= 1.01  # rounded down

