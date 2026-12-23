"""Access to STAMP's tile cache (one zip of tile images per slide).

Everything the pipeline knows about the cache's format lives here. The cache is
written by `stamp.preprocessing.tiling.tiles_with_cache`, unchanged, so it is
shared with plain `stamp preprocess`. Only for tiles larger than `RULES_PX` it is
written here (`write_large_tiles`), to look for texture at the size that was tuned.
"""

import json
import re
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import numpy.typing as npt
from PIL import Image

from stamp.preprocessing import tiling
from stamp.preprocessing.slides.rules_size import RULES_PX, rules_copy
from stamp.types import (
    EXTENSION_TO_FORMAT,
    ImageExtension,
    Microns,
    SlideMPP,
    SlidePixels,
    TilePixels,
)

MAX_SUPERTILE_SIZE_SLIDE_PX = SlidePixels(2**10)
"""The supertile size `stamp preprocess` passes to the tiler. It is part of the
cache key, so it must match for the two to share a cache."""

PARAMS_MEMBER = "tiler_params.json"

TilePosition = tuple[float, float]
"""(x_um, y_um) of a tile's top-left corner on its slide."""


def cache_file_for(
    slide_path: Path,
    *,
    cache_dir: Path,
    cache_tiles_ext: ImageExtension,
    tile_size_um: Microns,
    tile_size_px: TilePixels,
    brightness_cutoff: int | None,
    canny_cutoff: float | None,
) -> Path:
    """The cache zip `tiles_with_cache` or `write_large_tiles` makes for these settings."""
    return tiling.cache_file_for(
        cache_dir,
        slide_path,
        _params(
            slide_path,
            cache_tiles_ext=cache_tiles_ext,
            tile_size_um=tile_size_um,
            tile_size_px=tile_size_px,
            brightness_cutoff=brightness_cutoff,
            canny_cutoff=canny_cutoff,
        ),
    )


def _params(
    slide_path: Path,
    *,
    cache_tiles_ext: ImageExtension,
    tile_size_um: Microns,
    tile_size_px: TilePixels,
    brightness_cutoff: int | None,
    canny_cutoff: float | None,
) -> dict:
    params = tiling.make_tiler_params(
        slide_path,
        cache_tiles_ext=cache_tiles_ext,
        tile_size_um=tile_size_um,
        tile_size_px=tile_size_px,
        max_supertile_size_slide_px=MAX_SUPERTILE_SIZE_SLIDE_PX,
        brightness_cutoff=brightness_cutoff,
        canny_cutoff=canny_cutoff,
    )
    if tile_size_px > RULES_PX:
        # `stamp preprocess` looks for texture at the full size, so it finds other tiles
        return {**params, "rules_px": RULES_PX}
    return dict(params)


def write_large_tiles(
    slide_path: Path,
    cache_file: Path,
    *,
    cache_tiles_ext: ImageExtension,
    tile_size_um: Microns,
    tile_size_px: TilePixels,
    brightness_cutoff: int | None,
    canny_cutoff: float | None,
    max_workers: int,
    default_slide_mpp: SlideMPP | None,
) -> None:
    """The cache for tiles larger than `RULES_PX`. Which tiles have enough texture is
    decided at `RULES_PX`, so they are the tiles a cache of that size has."""
    params = _params(
        slide_path,
        cache_tiles_ext=cache_tiles_ext,
        tile_size_um=tile_size_um,
        tile_size_px=tile_size_px,
        brightness_cutoff=brightness_cutoff,
        canny_cutoff=canny_cutoff,
    )
    tiles = tiling.tiles_with_cache(
        slide_path,
        cache_dir=None,
        cache_tiles_ext=cache_tiles_ext,
        tile_size_um=tile_size_um,
        tile_size_px=tile_size_px,
        max_supertile_size_slide_px=MAX_SUPERTILE_SIZE_SLIDE_PX,
        max_workers=max_workers,
        brightness_cutoff=brightness_cutoff,
        canny_cutoff=None,
        default_slide_mpp=default_slide_mpp,
    )
    options = {"icc_profile": None} if cache_tiles_ext == "png" else {}
    # Moved into place when complete, so a cache is never half written
    with tempfile.NamedTemporaryFile(dir=cache_file.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with ZipFile(path, "w") as cache:
            cache.writestr(PARAMS_MEMBER, json.dumps(params))
            for tile in tiles:
                if canny_cutoff is not None and not tiling._has_enough_texture(
                    rules_copy(tile.image, saved=False), cutoff=canny_cutoff
                ):
                    continue
                x, y = float(tile.coordinates.x), float(tile.coordinates.y)
                with cache.open(f"tile_({x}, {y}).{cache_tiles_ext}", "w") as member:
                    tile.image.save(
                        member, format=EXTENSION_TO_FORMAT[cache_tiles_ext], **options
                    )
        path.rename(cache_file)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def tile_members(cache: ZipFile) -> dict[TilePosition, str]:
    """Map tile position -> zip member name for every tile in a cache zip."""
    params = json.loads(cache.read(PARAMS_MEMBER).decode())
    ext = re.escape(params.get("tile_ext", "jpg"))
    pattern = re.compile(rf"tile_\((\d+\.\d+), (\d+\.\d+)\)\.{ext}")
    members = {}
    for name in cache.namelist():
        if match := pattern.fullmatch(name):
            members[(float(match.group(1)), float(match.group(2)))] = name
    return members


def read_tile_positions(cache_file: Path) -> npt.NDArray[np.float64]:
    """(N, 2) positions in um of every tile in a cache zip, in no particular order."""
    with ZipFile(cache_file) as cache:
        positions = list(tile_members(cache))
    return np.array(positions, dtype=np.float64).reshape(-1, 2)


class TileReader:
    """Reads tile images from cache zips, keeping each zip open between reads.

    Not shared between processes: create one per DataLoader worker (opening is
    lazy, so a reader created before the workers fork starts with no open files).
    """

    def __init__(self) -> None:
        self._open: dict[str, tuple[ZipFile, dict[TilePosition, str]]] = {}

    def read(self, cache_file: str, position: TilePosition) -> Image.Image:
        if cache_file not in self._open:
            cache = ZipFile(cache_file)
            self._open[cache_file] = (cache, tile_members(cache))
        cache, members = self._open[cache_file]
        try:
            member = members[position]
        except KeyError:
            raise KeyError(f"no tile at {position} in {cache_file}") from None
        with cache.open(member) as fp:
            image = Image.open(fp)
            image.load()
        return image

    def close(self) -> None:
        for cache, _ in self._open.values():
            cache.close()
        self._open.clear()
