"""The OpenCV pixel operations give what scipy and numpy give."""

import numpy as np
import pytest
from scipy import ndimage

from stamp.preprocessing.slides import image_ops

SQUARE = np.ones((3, 3))


def masks():
    rng = np.random.default_rng(0)
    for share in (0, 0.02, 0.3, 0.6, 0.9, 1):
        yield rng.random((61, 47)) < share
        yield ndimage.gaussian_filter(rng.random((61, 47)), 2) < np.clip(share, 0.45, 0.55)


@pytest.mark.parametrize("mask", masks())
def test_masks_match_scipy(mask):
    for n in (1, 2, 6):
        assert (image_ops.dilate(mask, n) == ndimage.binary_dilation(mask, iterations=n)).all()
        assert (image_ops.erode(mask, n) == ndimage.binary_erosion(mask, iterations=n)).all()
    opened = ndimage.binary_opening(mask, structure=np.ones((2, 2)))
    assert (image_ops.open_square(mask) == opened).all()
    for diagonal in (False, True):
        labels, _ = ndimage.label(mask, structure=SQUARE if diagonal else None)
        big = mask & (np.bincount(labels.ravel())[labels] >= 9)
        assert (image_ops.at_least(mask, 9, diagonal) == big).all()


def test_blur_and_percentile_match():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (61, 47, 3), np.uint8)
    for sigma in (1, 1.2):
        blurred = ndimage.gaussian_filter(image.astype(np.float32), (sigma, sigma, 0))
        assert np.abs(image_ops.blur(image.astype(np.float32), sigma) - blurred).max() < 1e-3
    for size in (60, 61):
        for q in (0, 50, 99, 100):
            channel = image[:size, :, 0]
            assert image_ops.percentile(channel, q) == pytest.approx(np.percentile(channel, q))


def test_hsv():
    colours = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 0, 255], [90, 90, 90], [0, 0, 0]]
    h, s, v = image_ops.hsv(np.array([colours], np.uint8))
    assert h[0] == pytest.approx([0, 120, 240, 300, 0, 0])
    assert s[0] == pytest.approx([1, 1, 1, 1, 0, 0])
    assert v[0] == pytest.approx([1, 1, 1, 1, 90 / 255, 0])
