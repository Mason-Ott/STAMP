"""See what the pen mask does: which pixels count as ink, and what the model gets.

    python scripts/pen_mask_preview.py --config cfg.yaml --out-dir preview/ LNM_A0114 LNM_C0035

Uses the `preprocessing`, `pipeline.filters` and `pipeline.stain` settings of the
config (a run's own `config.yaml` works), and the same code as the extract step.
Slides are tiled into the config's tile cache if they aren't yet (unless
--cached-only). No GPU or feature extractor is needed.

Writes, per slide:
  <slide>_overview.png  the slide, with the colour ink found outlined: green for
                        blue/green ink, yellow for red ink; and boxes around tiles
                        where the per-tile rules find at least 1% ink: magenta for
                        black ink and black lines, cyan for blue/teal ink
  <slide>_tiles.png     the tiles with the most ink, one per row:
                        raw | ink outlined in green | what the model gets
  <slide>_tiles.csv     every tile: share of ink (all of it, as the extract step
                        masks it), then per colour (red: the slide's red ink;
                        blue_teal: the slide's blue/green ink and the per-tile
                        blue/teal rule; black: black ink and black lines; colours can
                        overlap), of glass, of red blood cells, and of white once
                        masked
and prints how many tiles would be dropped at several limits on the white share. The
pipeline itself doesn't drop tiles for this.
"""

import argparse
import csv
import dataclasses
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage

from stamp.preprocessing.pipeline.config import PipelineConfig
from stamp.preprocessing.pipeline.plan import extraction_settings
from stamp.preprocessing.slides.filters import rbc_pixels
from stamp.preprocessing.slides.pen_mask import (
    PenMaskRule,
    SlidePenMask,
    black_ink,
    black_lines,
    cool_ink,
    ink_mask,
    red_ink,
    slide_mosaic,
)
from stamp.preprocessing.slides.tile_quality import blue_teal_ink
from stamp.preprocessing.slides.rules_size import enlarge, rules_copy, rules_px
from stamp.preprocessing.slides.tile_cache import (
    TileReader,
    cache_file_for,
    read_tile_positions,
)
from stamp.preprocessing.config import PreprocessingConfig
from stamp.preprocessing.steps import extract, tile

WHITE_LIMITS = (0.30, 0.45, 0.60, 0.75, 0.90)
COOL_COLOUR, RED_COLOUR = (0, 200, 0), (255, 200, 0)
BLACK_BOX, BLUE_TEAL_BOX = (255, 0, 255), (0, 200, 255)
BOX_SHARE = 0.01


def outline(rgb: np.ndarray, mask: np.ndarray, colour, width: int = 2) -> np.ndarray:
    out = rgb.copy()
    out[mask & ~ndimage.binary_erosion(mask, iterations=width)] = colour
    return out


def _cache_path(slide_path: Path, pre: PreprocessingConfig) -> Path:
    """The tile cache `tile.ensure_tile_cache` uses for this slide and config."""
    return cache_file_for(
        slide_path,
        cache_dir=pre.cache_dir or pre.output_dir / "tile_cache",
        cache_tiles_ext=pre.cache_tiles_ext,
        tile_size_um=pre.tile_size_um,
        tile_size_px=pre.tile_size_px,
        brightness_cutoff=pre.brightness_cutoff,
        canny_cutoff=pre.canny_cutoff,
    )


def preview(
    slide_path: Path, pre: PreprocessingConfig, cfg: PipelineConfig, out: Path, rows: int
) -> None:
    settings = extraction_settings(pre, cfg)
    rule = settings.pen_mask or PenMaskRule()
    settings = dataclasses.replace(settings, pen_mask=rule)
    cache = tile.ensure_tile_cache(
        slide_path,
        tile.TilingSettings.from_config(
            pre,
            cache_dir=pre.cache_dir or pre.output_dir / "tile_cache",
            drop_edge_tiles=cfg.drop_edge_tiles,
            overview_dir=out,
        ),
    )
    name, size = slide_path.stem, int(pre.tile_size_px)
    positions = [(float(x), float(y)) for x, y in read_tile_positions(cache)]
    if not positions:
        print(f"{name}: no tiles")
        return

    picture, origin, cells = slide_mosaic(cache, pre.tile_size_um, rule.cell_um)
    marked = picture
    by_colour: dict[str, SlidePenMask] = {}
    slide_ink = None
    if rule.colour:
        for colour_name, find, colour in (
            ("blue_teal", cool_ink, COOL_COLOUR),
            ("red", red_ink, RED_COLOUR),
        ):
            found = find(picture)
            if rule.dilation_cells:
                found = ndimage.binary_dilation(found, iterations=rule.dilation_cells)
            marked = outline(marked, found, colour)
            by_colour[colour_name] = SlidePenMask(found, origin, cells, pre.tile_size_um)
        # the same as slide_pen_mask: dilating each colour and joining them is
        # dilating them joined
        slide_ink = SlidePenMask(
            by_colour["blue_teal"].mask | by_colour["red"].mask,
            origin,
            cells,
            pre.tile_size_um,
        )
    reader = TileReader()
    try:
        table, inks = [], []
        for position in positions:
            rgb = np.asarray(
                rules_copy(reader.read(str(cache), position)).convert("RGB")
            )
            px = rules_px(size)
            ink = ink_mask(
                rgb, rule, None if slide_ink is None else slide_ink.for_tile(position, px)
            )
            none = np.zeros(rgb.shape[:2], bool)
            red = by_colour["red"].for_tile(position, px) if by_colour else none
            cool = by_colour["blue_teal"].for_tile(position, px) if by_colour else none
            if rule.blue_teal:
                cool = cool | blue_teal_ink(rgb)
            black = black_ink(rgb, rule)
            black = none if black is None else black
            if rule.black_lines:
                black = black | black_lines(rgb)
            glass = (
                np.asarray(Image.fromarray(rgb).convert("L"))
                >= settings.background_cutoff
            )
            table.append(
                (
                    *position,
                    ink.mean(),
                    red.mean(),
                    cool.mean(),
                    black.mean(),
                    glass.mean(),
                    (rbc_pixels(rgb) & ~ink).mean(),
                    (glass | ink).mean(),
                )
            )
            inks.append(ink)

        with (out / f"{name}_tiles.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "x_um", "y_um", "ink", "red", "blue_teal", "black",
                    "glass", "red_blood_cells", "white_after_mask",
                ]
            )
            writer.writerows([*r[:2], *(round(float(v), 4) for v in r[2:])] for r in table)

        share = np.array([r[2] for r in table])
        white = np.array([r[8] for r in table])
        draw = ImageDraw.Draw(overview := Image.fromarray(marked))
        for r in table:
            for value, colour in ((r[5], BLACK_BOX), (r[4], BLUE_TEAL_BOX)):
                if value >= BOX_SHARE:
                    col = round((r[0] - origin[0]) / pre.tile_size_um)
                    row = round((r[1] - origin[1]) / pre.tile_size_um)
                    draw.rectangle(
                        (col * cells, row * cells, (col + 1) * cells - 1, (row + 1) * cells - 1),
                        outline=colour,
                    )
                    break
        overview.save(out / f"{name}_overview.png")
        inky = np.argsort(-share, kind="stable")[:rows]
        inky = inky[share[inky] > 0]
        if len(inky):
            locations = [(str(cache), positions[i]) for i in inky]
            stain = extract._slide_stains(
                locations, settings, {str(cache): slide_ink}, size
            ).get(str(cache), extract._normaliser(settings))
            sheet = Image.new("RGB", (3 * size + 20, len(inky) * (size + 10)), "white")
            draw = ImageDraw.Draw(sheet)
            for row, i in enumerate(inky):
                raw = reader.read(str(cache), positions[i]).convert("RGB")
                colour_ink = (
                    None
                    if slide_ink is None
                    else slide_ink.for_tile(positions[i], rules_px(size))
                )
                model, _ = extract.prepare_tile(raw, stain, settings, colour_ink)
                shown = Image.fromarray(outline(np.asarray(raw), enlarge(inks[i], raw.size), COOL_COLOUR))
                for column, image in enumerate((raw, shown, model)):
                    box = (column * (size + 10), row * (size + 10))
                    sheet.paste(image, box)
                    draw.rectangle(
                        (*box, box[0] + size - 1, box[1] + size - 1), outline="grey"
                    )
            sheet.save(out / f"{name}_tiles.png")
    finally:
        reader.close()

    dropped = ", ".join(f">{x:.0%}: {int((white > x).sum())}" for x in WHITE_LIMITS)
    print(
        f"{name}: {len(positions)} tiles, {int((share > 0).sum())} with ink; "
        f"tiles by white share once masked: {dropped}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("slides", nargs="+", help="slide names without extension, or paths")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=20, help="tiles per slide to show")
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="skip slides without a tile cache for the config, instead of tiling them",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    pre = PreprocessingConfig(**config["preprocessing"])
    cfg = PipelineConfig(**config["pipeline"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for slide in args.slides:
        path = Path(slide)
        if not path.is_file():
            found = sorted(
                p for p in pre.wsi_dir.glob(f"**/{slide}.*") if p.suffix != ".zip"
            )
            if not found:
                print(f"{slide}: not found in {pre.wsi_dir}")
                continue
            path = found[0]
        if args.cached_only and not _cache_path(path, pre).exists():
            print(f"{path.stem}: skipped, no tile cache")
            continue
        preview(path, pre, cfg, args.out_dir, args.rows)


if __name__ == "__main__":
    main()
