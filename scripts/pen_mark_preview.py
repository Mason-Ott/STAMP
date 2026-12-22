"""Preview which tiles each tiling filter removes (brightness, pen marks, few edges,
low tissue share). Images only.

    python scripts/pen_mark_preview.py slide1.svs /path/to/slides/ \
        --config configs/crc_pipeline.yaml --out-dir pen_preview/

Every slide is tiled from scratch with STAMP's tiler (`stamp.preprocessing.tiling`);
nothing is cached. Each tile is removed by the first filter that rejects it:

  brightness   supertile too bright (`brightness_cutoff` in the config)   grey
  black/blue/green/red pen   the pen rule below
  canny        too few edges (`canny_cutoff` in the config)               orange
  low tissue   share of tissue pixels (grey < `--background-cutoff`,
               default 220, as the `tissue` strategy) below `--min-tissue`
               (default 0.5)                                              magenta

Outputs, in `<out-dir>`:
  `<slide>_filters.png`  a thumbnail with every removed tile outlined (outlines
                         only, no fill) in its filter's colour.
  `<slide>_kept.png`     only the tiles that passed every filter, as a plain grid
                         (no text, no gaps), in reading order: top to bottom,
                         left to right by position on the slide. For scanning the
                         selection for bad tiles.

Tiles that run past the edge of the scan are dropped as in the pipeline and not
drawn. Tiles with no outline are the ones kept. Tile settings (size, cutoffs,
workers) come from the `preprocessing` section of `--config`.

The pen rule runs on every tile that gets past the brightness rule (before the
"few edges" rule, which smooth solid ink would otherwise fail). Edit
`pen_kind` to taste; the defaults are placeholders.

  black  pixel: R, G, B all below a cutoff with a spread between channels of at most
         `--max-chroma`. `--black-level CUTOFF:FRACTION` (repeatable) removes a tile
         at that share of such pixels (default 55:0.12). A second level such as 25:0.003
         would also catch tiles with only a few very dark pixels.
  blue   pixel: blue / max(red, green) is above the ratio (blue beats both red and
         green by that factor).
  green  pixel: green / red is above the ratio, and blue / green is at most
         `--green-max-blue` (so teal ink, which has a lot of blue, still counts,
         but blue ink does not).

  red    pixel: red / (green + blue) is above the ratio. Pink and red tissue stay well
         under it, so the ratios are high (a ratio of 7 is red with almost no
         green or blue).
  cool   pixel: (green + blue) / red is above the ratio, i.e. red is low against the
         other two (tissue is red and pink, so this is probably ink). A tile it
         removes is called blue or green by the blue/green balance of those pixels.

Ratios, not differences, so a tint counts the same on dark and pale ink. The tissue
is mostly red and pink, so red is the channel the others are compared with. Every
channel gets +1 before dividing, and pixels whose brightest channel is below
`--min-value` are ignored for blue and green (very dark ones are the black rule's).

Blue and green have several levels, each a RATIO:FRACTION pair: a tile is removed if
for any level at least FRACTION of its pixels pass that level's RATIO, so a mild
tint is needed over a big share of the tile, a strong colour over a small one.
Give `--blue-level` / `--green-level` / `--cool-level` / `--red-level` once per level (replacing the defaults).
A removed tile is drawn in the colour of the kind that triggered it furthest past
its limit.

Like the pipeline's tiler, this holds the tiles of a slide in memory while it runs.
"""

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import openslide
import yaml
from PIL import Image, ImageDraw

from stamp.preprocessing import tiling
from stamp.preprocessing.config import PreprocessingConfig
from stamp.preprocessing.data.bags import SlideInfo
from stamp.preprocessing.slides.filters import PenRule, pen_kind
from stamp.preprocessing.slides.geometry import tiles_inside_slide
from stamp.preprocessing.slides.overview import read_thumbnail
from stamp.preprocessing.slides.tile_cache import MAX_SUPERTILE_SIZE_SLIDE_PX
from stamp.preprocessing.steps.sample import tissue_fraction
from stamp.preprocessing.slides.wsi import WsiMetadata, read_wsi_metadata

WSI_SUFFIXES = {
    ".svs", ".ndpi", ".tif", ".tiff", ".mrxs", ".scn", ".vms", ".vmu", ".bif",
    ".svslide", ".czi", ".dcm",
}  # fmt: skip

OUTLINES = {  # group -> RGBA outline colour
    "brightness": (110, 110, 110, 230),
    "canny": (255, 140, 0, 255),
    "low tissue": (220, 0, 200, 255),
    "black pen": (0, 0, 0, 255),
    "blue pen": (0, 80, 255, 255),
    "green pen": (0, 170, 0, 255),
    "red pen": (230, 0, 0, 255),
}

PEN_KINDS = ("black pen", "blue pen", "green pen", "red pen")
FILTER_ORDER = ("brightness", *PEN_KINDS, "canny", "low tissue")


def _key(x_um: float, y_um: float) -> tuple[int, int]:
    return round(x_um * 1000), round(y_um * 1000)


def all_grid_tiles(
    wsi: WsiMetadata, tile_size_um: float, supertile_size_slide_px: int, k: int
) -> npt.NDArray[np.float64]:
    """Top-left corner (um) of every tile of the tiler's grid, background included.
    Same layout as `tiling._supertiles`: supertiles of k x k tiles."""
    xs = np.arange(0, wsi.width_px, supertile_size_slide_px) * wsi.mpp
    ys = np.arange(0, wsi.height_px, supertile_size_slide_px) * wsi.mpp
    offsets = np.arange(k) * tile_size_um
    x = (xs[:, None] + offsets[None, :]).ravel()
    y = (ys[:, None] + offsets[None, :]).ravel()
    xx, yy = np.meshgrid(x, y)
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def classify_tiles(
    slide_path: Path,
    pre: PreprocessingConfig,
    rule: PenRule,
    min_tissue: float,
    background_cutoff: int,
    grid_tile_px: int,
    max_removed_images: int = 0,
) -> tuple[
    WsiMetadata,
    dict[str, npt.NDArray[np.float64]],
    list[Image.Image],
    dict[str, list[Image.Image]],
]:
    """Tile `slide_path` and sort the tiles by what happened to them.

    Returns the slide's metadata and {filter name (see FILTER_ORDER) | "kept":
    (N, 2) positions in um}, and the kept tiles' images (`grid_tile_px` square, in
    reading order). "kept" are the tiles that pass everything. A tile counts
    for the first filter that rejects it: brightness, pen, canny, low tissue.
    """
    wsi = read_wsi_metadata(slide_path, default_mpp=pre.default_slide_mpp)
    tile_um = float(pre.tile_size_um)

    # Same supertile geometry as `tiling._supertiles`.
    k = max(int((MAX_SUPERTILE_SIZE_SLIDE_PX * wsi.mpp) // tile_um), 1)
    supertile_px = int(np.ceil(tile_um / wsi.mpp)) * k
    grid = all_grid_tiles(wsi, tile_um, supertile_px, k)

    slide = openslide.open_slide(slide_path)
    found: dict[str, list[tuple[float, float]]] = {
        name: [] for name in (*FILTER_ORDER, "kept")
    }
    survivors: set[tuple[int, int]] = set()
    kept_images: dict[tuple[int, int], Image.Image] = {}
    removed_images: dict[str, list[Image.Image]] = {k: [] for k in PEN_KINDS}
    try:
        for tile in tiling._tiles(
            slide=slide,
            tile_size_um=pre.tile_size_um,
            tile_size_px=pre.tile_size_px,
            max_supertile_size_slide_px=MAX_SUPERTILE_SIZE_SLIDE_PX,
            max_workers=pre.max_workers,
            brightness_cutoff=pre.brightness_cutoff,
            default_slide_mpp=pre.default_slide_mpp,
        ):
            xy = (float(tile.coordinates.x), float(tile.coordinates.y))
            survivors.add(_key(*xy))
            # Pen first: smooth solid ink has few edges, so the "few edges" rule
            # would otherwise swallow it as background and it would never show.
            kind = pen_kind(tile.image, rule)
            if kind is not None:
                found[kind].append(xy)
                if len(removed_images[kind]) < max_removed_images:
                    removed_images[kind].append(
                        tile.image.convert("RGB").resize(
                            (grid_tile_px, grid_tile_px), Image.Resampling.BOX
                        )
                    )
            elif pre.canny_cutoff is not None and not tiling._has_enough_texture(
                tile.image, cutoff=pre.canny_cutoff
            ):
                found["canny"].append(xy)
            elif tissue_fraction(tile.image, background_cutoff) < min_tissue:
                found["low tissue"].append(xy)
            else:
                found["kept"].append(xy)
                kept_images[_key(*xy)] = tile.image.convert("RGB").resize(
                    (grid_tile_px, grid_tile_px), Image.Resampling.BOX
                )
    finally:
        slide.close()

    # Tiles in supertiles the brightness rule dropped never reach the loop above.
    found["brightness"] += [xy for xy in grid.tolist() if _key(*xy) not in survivors]

    groups = {name: np.array(xy).reshape(-1, 2) for name, xy in found.items()}
    # The pipeline drops tiles that run past the scan's edge; so don't count them.
    for name, coords in groups.items():
        if len(coords):
            groups[name] = coords[
                tiles_inside_slide(coords, tile_size_um=tile_um, wsi=wsi)
            ]
    # reading order: rows of the slide top to bottom, left to right within a row
    kept = sorted(groups["kept"].tolist(), key=lambda xy: (xy[1], xy[0]))
    return wsi, groups, [kept_images[_key(*xy)] for xy in kept], removed_images


def save_grid(output: Path, images: list[Image.Image], columns: int) -> None:
    """The tiles side by side, `columns` per row, nothing between them."""
    if not images:
        return
    size = images[0].width
    rows = -(-len(images) // columns)
    grid = Image.new("RGB", (min(columns, len(images)) * size, rows * size), "white")
    for i, image in enumerate(images):
        grid.paste(image, (i % columns * size, i // columns * size))
    output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output)


def save_preview(
    output: Path,
    *,
    slide_path: Path,
    wsi: WsiMetadata,
    outlined: dict[str, npt.NDArray[np.float64]],
    n_kept: int,
    tile_size_um: float,
    max_dimension: int,
) -> None:
    """Thumbnail with the `outlined` tiles drawn as outlines (group -> colour in
    OUTLINES)."""
    info = SlideInfo(
        slide_id=slide_path.stem,
        slide_path=str(slide_path),
        mpp=wsi.mpp,
        width_px=wsi.width_px,
        height_px=wsi.height_px,
        cache_file=None,
        n_tiles=n_kept,
        n_edge_tiles_dropped=0,
    )
    thumbnail = read_thumbnail(info, max_dimension).convert("RGBA")
    scale = np.array([thumbnail.width / wsi.width_px, thumbnail.height / wsi.height_px])
    tile_px = tile_size_um / wsi.mpp * scale
    line_width = max(1, round(max(thumbnail.size) / 2000))

    overlay = Image.new("RGBA", thumbnail.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for name, coords in outlined.items():  # later groups are drawn on top
        for top_left in coords / wsi.mpp * scale:
            draw.rectangle(
                (*top_left, *(top_left + tile_px)),
                outline=OUTLINES[name],
                width=line_width,
            )

    caption = f"{slide_path.stem}: {n_kept} kept | " + ", ".join(
        f"{name} removed {len(coords)}" for name, coords in outlined.items()
    )
    draw.rectangle((0, 0, 7 * len(caption) + 12, 22), fill=(255, 255, 255, 220))
    draw.text((6, 5), caption, fill=(0, 0, 0, 255))

    output.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(thumbnail, overlay).convert("RGB").save(output)


def find_slides(inputs: Iterable[Path]) -> list[Path]:
    slides: list[Path] = []
    for path in inputs:
        if path.is_dir():
            slides += sorted(
                p for p in path.rglob("*") if p.suffix.lower() in WSI_SUFFIXES
            )
        elif path.is_file():
            slides.append(path)
        else:
            raise FileNotFoundError(path)
    return slides


def _cutoff_level(text: str) -> tuple[int, float]:
    cutoff, fraction = text.split(":")
    return int(cutoff), float(fraction)


def _level(text: str) -> tuple[float, float]:
    ratio, _, fraction = text.partition(":")
    try:
        return float(ratio), float(fraction)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected RATIO:FRACTION, got {text!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("slides", nargs="+", type=Path, help="WSI files or folders")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-tissue", type=float, default=0.5,
                        help="remove a tile if less than this share of its pixels is "
                        "tissue (default 0.5; 0 turns the filter off)")  # fmt: skip
    parser.add_argument("--background-cutoff", type=int, default=220,
                        help="a pixel is tissue if its grey value is below this "
                        "(default 220, as the `tissue` sampling strategy)")  # fmt: skip
    parser.add_argument("--grid-tile-px", type=int, default=64,
                        help="side of each tile in <slide>_kept.png (default 64)")  # fmt: skip
    parser.add_argument("--grid-columns", type=int, default=64,
                        help="tiles per row in <slide>_kept.png (default 64)")  # fmt: skip
    parser.add_argument("--removed-gallery", type=int, default=0, metavar="N",
                        help="also save <slide>_removed_<kind>.png: up to N of the tiles "
                        "each pen kind removed, as a plain grid (default 0 = off)")  # fmt: skip
    parser.add_argument("--black-level", action="append", type=_cutoff_level,
                        metavar="CUTOFF:FRACTION",
                        help="black ink level (repeatable): remove a tile if this share of "
                        "its pixels has R, G and B all below CUTOFF; default 55:0.12; add e.g. "
                        "25:0.003 to also catch a few very dark pixels")  # fmt: skip
    parser.add_argument("--max-chroma", type=int, default=30,
                        help="pen pixel: max(R,G,B) - min(R,G,B) at most this")  # fmt: skip
    parser.add_argument("--blue-level", action="append", type=_level,
                        metavar="RATIO:FRACTION",
                        help="blue ink level (repeatable); default 1.8:0.25 and 2.0:0.01")  # fmt: skip
    parser.add_argument("--green-level", action="append", type=_level,
                        metavar="RATIO:FRACTION",
                        help="green ink level (repeatable); default 1.3:0.10 and 1.8:0.01")  # fmt: skip
    parser.add_argument("--cool-level", action="append", type=_level,
                        metavar="RATIO:FRACTION",
                        help="(green+blue)/red level (repeatable); default 2.4:0.25 and 3.0:0.03")  # fmt: skip
    parser.add_argument("--red-level", action="append", type=_level,
                        metavar="RATIO:FRACTION",
                        help="red/(green+blue) level (repeatable); default 4:0.1 and 6:0.03")  # fmt: skip
    parser.add_argument("--green-max-blue", type=float, default=1.25,
                        help="green pixel: blue/green at most this")  # fmt: skip
    parser.add_argument("--min-value", type=int, default=30,
                        help="blue/green pixel: brightest channel at least this")  # fmt: skip
    args = parser.parse_args()

    pre = PreprocessingConfig(
        **yaml.safe_load(args.config.read_text())["preprocessing"]
    )
    rule = PenRule(
        black_levels=tuple(args.black_level or [(55, 0.12)]),
        max_chroma=args.max_chroma,
        blue_levels=tuple(args.blue_level or [(1.8, 0.25), (2.0, 0.01)]),
        green_levels=tuple(args.green_level or [(1.3, 0.10), (1.8, 0.01)]),
        red_levels=tuple(args.red_level or [(4, 0.1), (6.0, 0.03)]),
        cool_levels=tuple(args.cool_level or [(2.4, 0.25), (3.0, 0.03)]),
        green_max_blue=args.green_max_blue,
        min_value=args.min_value,
    )

    slides = find_slides(args.slides)
    for i, slide_path in enumerate(slides, 1):
        try:
            wsi, groups, kept_images, removed_images = classify_tiles(
                slide_path, pre, rule, args.min_tissue, args.background_cutoff,
                args.grid_tile_px, args.removed_gallery,
            )
            for kind, images in removed_images.items():
                save_grid(
                    args.out_dir / f"{slide_path.stem}_removed_{kind.split()[0]}.png",
                    images,
                    args.grid_columns // 4 or 1,
                )
            common = dict(
                slide_path=slide_path,
                wsi=wsi,
                tile_size_um=float(pre.tile_size_um),
                max_dimension=pre.visualisation_max_dimension,
                n_kept=len(groups["kept"]),
            )
            save_preview(
                args.out_dir / f"{slide_path.stem}_filters.png",
                outlined={name: groups[name] for name in FILTER_ORDER},
                **common,
            )
            save_grid(
                args.out_dir / f"{slide_path.stem}_kept.png",
                kept_images,
                args.grid_columns,
            )
            print(
                f"[{i}/{len(slides)}] {slide_path.name}: kept {len(groups['kept'])}, "
                + ", ".join(f"{n} {len(groups[n])}" for n in FILTER_ORDER)
            )
        except Exception as error:  # one bad slide shouldn't stop a batch
            print(f"[{i}/{len(slides)}] {slide_path.name}: FAILED ({error!r})",
                  file=sys.stderr)  # fmt: skip


if __name__ == "__main__":
    main()
