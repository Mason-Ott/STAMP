"""See what the pen mask does: which pixels count as ink, and what the model gets.

    python scripts/pen_mask_preview.py --config cfg.yaml --out-dir preview/ LNM_A0114 LNM_C0035

Uses the `preprocessing`, `pipeline.filters` and `pipeline.stain` settings of the
config (a run's own `config.yaml` works), and the same code as the extract step.
Slides are tiled into the config's tile cache if they aren't yet. No GPU or feature
extractor is needed.

Writes, per slide:
  <slide>_overview.png  the slide, with the colour ink found outlined: green for
                        blue/green ink, yellow for red ink
  <slide>_tiles.png     the tiles with the most ink, one per row:
                        raw | ink outlined in green | what the model gets
  <slide>_tiles.csv     every tile: share of ink, of glass, of red blood cells, and
                        of white once masked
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
    black_ink,
    cool_ink,
    red_ink,
    slide_mosaic,
    slide_pen_mask,
)
from stamp.preprocessing.slides.rules_size import enlarge, rules_copy, rules_px
from stamp.preprocessing.slides.tile_cache import TileReader, read_tile_positions
from stamp.preprocessing.config import PreprocessingConfig
from stamp.preprocessing.steps import extract, tile

WHITE_LIMITS = (0.30, 0.45, 0.60, 0.75, 0.90)
COOL_COLOUR, RED_COLOUR = (0, 200, 0), (255, 200, 0)


def outline(rgb: np.ndarray, mask: np.ndarray, colour, width: int = 2) -> np.ndarray:
    out = rgb.copy()
    out[mask & ~ndimage.binary_erosion(mask, iterations=width)] = colour
    return out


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

    picture, _, _ = slide_mosaic(cache, pre.tile_size_um, rule.cell_um)
    marked = picture
    if rule.colour:
        for find, colour in ((cool_ink, COOL_COLOUR), (red_ink, RED_COLOUR)):
            found = find(picture)
            if rule.dilation_cells:
                found = ndimage.binary_dilation(found, iterations=rule.dilation_cells)
            marked = outline(marked, found, colour)
    Image.fromarray(marked).save(out / f"{name}_overview.png")

    slide_ink = slide_pen_mask(cache, pre.tile_size_um, rule)
    reader = TileReader()
    try:
        table, inks = [], []
        for position in positions:
            rgb = np.asarray(
                rules_copy(reader.read(str(cache), position)).convert("RGB")
            )
            ink = np.zeros(rgb.shape[:2], bool)
            if slide_ink is not None:
                ink |= slide_ink.for_tile(position, rules_px(size))
            if (black := black_ink(rgb, rule)) is not None:
                ink |= black
            glass = (
                np.asarray(Image.fromarray(rgb).convert("L"))
                >= settings.background_cutoff
            )
            table.append(
                (
                    *position,
                    ink.mean(),
                    glass.mean(),
                    (rbc_pixels(rgb) & ~ink).mean(),
                    (glass | ink).mean(),
                )
            )
            inks.append(ink)

        with (out / f"{name}_tiles.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["x_um", "y_um", "ink", "glass", "red_blood_cells", "white_after_mask"]
            )
            writer.writerows([*r[:2], *(round(float(v), 4) for v in r[2:])] for r in table)

        share = np.array([r[2] for r in table])
        white = np.array([r[5] for r in table])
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
        preview(path, pre, cfg, args.out_dir, args.rows)


if __name__ == "__main__":
    main()
