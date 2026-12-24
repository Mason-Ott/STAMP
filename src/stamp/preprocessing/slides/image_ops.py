"""Pixel operations on tiles, with OpenCV: about 10 times faster than numpy and scipy.

They give what `scipy.ndimage` gives with its defaults: neighbours are the 4 pixels that share
a side, and nothing outside the image is set. Masks are height x width bool arrays.
"""

import cv2
import numpy as np
import numpy.typing as npt

Mask = npt.NDArray[np.bool_]

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_SQUARE = np.ones((2, 2), np.uint8)


def _bytes(mask: Mask) -> npt.NDArray[np.uint8]:
    return np.ascontiguousarray(mask).view(np.uint8)


def hsv(
    rgb: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Hue (0-360), saturation (0-1) and value (0-1) of a height x width x 3 image."""
    hue, saturation, value = cv2.split(
        cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
    )
    return hue, saturation, value


def darkest_brightest(
    rgb: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The lowest and the highest channel of every pixel."""
    r, g, b = cv2.split(rgb)
    return cv2.min(cv2.min(r, g), b), cv2.max(cv2.max(r, g), b)


def dilate(mask: Mask, iterations: int) -> Mask:
    """`ndimage.binary_dilation`"""
    return cv2.dilate(_bytes(mask), _CROSS, iterations=iterations).view(bool)


def erode(mask: Mask, iterations: int) -> Mask:
    """`ndimage.binary_erosion`"""
    return cv2.erode(
        _bytes(mask),
        _CROSS,
        iterations=iterations,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).view(bool)


def open_square(mask: Mask) -> Mask:
    """`ndimage.binary_opening` with a square of 2 x 2 pixels."""
    eroded = cv2.erode(
        _bytes(mask),
        _SQUARE,
        anchor=(1, 1),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return cv2.dilate(eroded, _SQUARE, anchor=(0, 0)).view(bool)


def close_disk(mask: Mask, width: int) -> Mask:
    """`mask` with every gap narrower than `width` pixels between its parts filled:
    a closing with a disk of that width. Pixels of `mask` always stay, and the edge of
    the image is not taken as a gap."""
    if width < 2 or not mask.any():
        return mask
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    padded = np.pad(_bytes(mask), width)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, disk)
    return closed[width:-width, width:-width].view(bool) | mask


def parts(
    mask: Mask, diagonal: bool = False
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """The connected parts of `mask`: the number of the part each pixel is in (0 = none), and
    for each number a row with x, y, width, height and pixels (row 0 is what isn't in `mask`)."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        _bytes(mask), connectivity=8 if diagonal else 4, ltype=cv2.CV_32S
    )
    return labels, stats


def at_least(mask: Mask, min_px: int, diagonal: bool = False) -> Mask:
    """The connected parts of `mask` with `min_px` pixels or more."""
    if not mask.any():
        return mask
    labels, stats = parts(mask, diagonal)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[labels]


def blur(image: npt.NDArray[np.float32], sigma: float) -> npt.NDArray[np.float32]:
    """`ndimage.gaussian_filter`, for each channel."""
    size = 2 * int(4 * sigma + 0.5) + 1
    return cv2.GaussianBlur(image, (size, size), sigma, borderType=cv2.BORDER_REFLECT)


def percentile(channel: npt.NDArray[np.uint8], q: float) -> float:
    """`np.percentile` of a whole-number image."""
    seen = np.cumsum(np.bincount(channel.ravel(), minlength=256))
    place = (channel.size - 1) * q / 100
    below = int(place)
    low = int(np.searchsorted(seen, below + 1))
    high = int(np.searchsorted(seen, min(below + 2, channel.size)))
    return low + (high - low) * (place - below)
