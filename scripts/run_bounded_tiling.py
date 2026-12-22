"""Run `stamp` with a memory-bounded tiler (same arguments as `stamp`).

    python scripts/run_bounded_tiling.py --config cfg.yaml preprocess

Why: `stamp.preprocessing.tiling._supertiles` submits every supertile read to its
thread pool at once. The readers outrun the single thread that encodes and zips
the tiles, so the finished supertiles pile up in RAM. At small tile sizes that is
harmless, but at 64 um a large slide needs tens of GB and the OOM killer takes the
process (and, on a desktop, the whole editor) down.

This wrapper swaps `_supertiles` for a version that keeps at most a few reads in
flight, and otherwise does exactly the same. The tiles it produces are identical.
It patches at run time, because tiling.py's source is hashed into every tile-cache
key: editing the file would invalidate all existing caches.
"""

import sys
from collections import deque
from concurrent import futures
from typing import cast

import numpy as np

import stamp.preprocessing.tiling as tiling

IN_FLIGHT_PER_WORKER = 2


def bounded_supertiles(
    slide,
    *,
    tile_size_um,
    tile_size_px,
    max_supertile_size_slide_px,
    max_workers,
    brightness_cutoff,
    default_slide_mpp,
):
    slide_mpp = cast(
        tiling.SlideMPP,
        tiling.get_slide_mpp_(slide, default_mpp=default_slide_mpp),
    )
    max_supertile_um = max_supertile_size_slide_px * slide_mpp
    len_of_supertile_in_tiles = max(int(max_supertile_um // tile_size_um), 1)
    tile_size_slide_px = int(np.ceil(tile_size_um / slide_mpp))
    supertile_size_slide_px = tiling.SlidePixels(
        tile_size_slide_px * len_of_supertile_in_tiles
    )
    supertile_size_tile_px = tiling.TilePixels(tile_size_px * len_of_supertile_in_tiles)
    supertile_size_um = tiling.Microns(supertile_size_slide_px * slide_mpp)

    def read(x_slide_px, y_slide_px):
        return tiling._Tile(
            image=slide.read_region(
                (x_slide_px, y_slide_px),
                0,
                (supertile_size_slide_px, supertile_size_slide_px),
            )
            .resize((supertile_size_tile_px, supertile_size_tile_px))
            .convert("RGB"),
            coordinates=tiling._XYCoords(
                x=tiling.Microns(x_slide_px * slide_mpp),
                y=tiling.Microns(y_slide_px * slide_mpp),
            ),
            size=supertile_size_um,
        )

    coords = iter(
        tiling._foreground_coords(
            slide=slide,
            tile_size_slide_px=supertile_size_slide_px,
            brightness_cutoff=brightness_cutoff,
            tiles_per_side=len_of_supertile_in_tiles,
        )
    )
    limit = max(1, max_workers * IN_FLIGHT_PER_WORKER)
    with futures.ThreadPoolExecutor(max_workers) as executor:
        pending: deque = deque()

        def submit_next() -> bool:
            c = next(coords, None)
            if c is None:
                return False
            pending.append(executor.submit(read, c.x, c.y))
            return True

        for _ in range(limit):
            if not submit_next():
                break
        while pending:
            result = pending.popleft().result()
            submit_next()  # keep the window full only as results are consumed
            yield result


tiling._supertiles = bounded_supertiles

if __name__ == "__main__":
    from stamp.__main__ import main

    sys.argv[0] = "stamp"
    main()
