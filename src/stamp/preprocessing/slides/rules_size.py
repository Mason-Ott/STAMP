"""The size at which tiles are judged, whatever size the model gets.

Every rule about pixels (ink, glass, red blood cells, blur, texture) was tuned on tiles
of 224 px: sizes of spots in pixels, widths of lines, the strength of edges. On larger
tiles (`preprocessing.tile_size_px`, for an extractor that takes more detail) the same
numbers would mean something else. So the rules look at a copy of `RULES_PX`, and what
they mark is enlarged to the tile. Tiles of `RULES_PX` or smaller are used as they are.

Lives outside `tiling.py` because that file's source is hashed into every tile-cache key.
"""

import io

import numpy as np
import numpy.typing as npt
from PIL import Image

RULES_PX = 224


def rules_px(tile_size_px: int) -> int:
    """The size the rules see a tile of `tile_size_px` at."""
    return min(int(tile_size_px), RULES_PX)


def rules_copy(tile: Image.Image, *, saved: bool = True) -> Image.Image:
    """The raw tile as the rules see it: the tile itself unless it is larger.

    The copy is what the tile cache has for tiles of `RULES_PX`, including the loss from
    saving it as JPEG, which halves the resolution of the colours. Without that loss the
    stain estimate shifts and the red blood cell rule marks up to twice as much.
    `saved=False` is the tile before it is saved, as the tiler judges it."""
    if tile.width <= RULES_PX:
        return tile
    copy = tile.convert("RGB").resize((RULES_PX, RULES_PX), Image.Resampling.BICUBIC)
    if not saved:
        return copy
    file = io.BytesIO()
    copy.save(file, format="JPEG")
    return Image.open(file).convert("RGB")


def enlarge(
    mask: npt.NDArray[np.bool_], size: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    """A mask found on `rules_copy`, for the whole tile. `size` is (width, height)."""
    if mask.shape == (size[1], size[0]):
        return mask
    return np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
