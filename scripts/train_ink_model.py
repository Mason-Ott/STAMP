"""Train a small model to mark what is not tissue, from the corrections made in QuPath.

    python scripts/train_ink_model.py --config docs/tile-quality-config.yaml
    python scripts/train_ink_model.py --config cfg.yaml --reviews new/ --corrections old/corrections

Learns from every tile that was checked in the Tile review tab, also those without any
marks: they teach the model what to leave alone, so check some tiles with blood, dark
tissue and folds too. The marks "blood" count as tissue.

Answers whether the model is better than the rules on images it has never seen:
  1. patients: the tiles are split in folds, all tiles of a patient in the same one. Each
     fold is marked by a model trained on the others.
  2. hospitals: each hospital is marked by a model trained on the others (if there are
     tiles with marks from more than one).
The rules' marks come from the reviews, so make those with the config to compare with.
The last model is trained on everything. It has no score of its own; 1 and 2 are the
estimate of how good it is.

Patients and hospitals come from the config's clinical table. Without it every slide counts
as a patient, and there is no test on hospitals.

Writes to <reviews>/ink_model/<date and time>/:
  report.txt       the comparison
  tiles.csv        the same per tile
  worst_tiles.png  where the model of test 1 is most wrong: raw, your marks, rules, model
                   (not written if it makes no mistakes)
  model.pt         read it with stamp.preprocessing.slides.ink_model.load_ink_model
"""

import argparse
import csv
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import openslide
import torch
import yaml
from PIL import Image, ImageDraw
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn import functional as F

from stamp.preprocessing.data.clinical import find_wsis, load_clinical_table
from stamp.preprocessing.pipeline.config import ClinicalColumns
from stamp.preprocessing.slides.ink_model import (
    InkModel,
    ink_probability,
    save_ink_model,
    to_input,
)
from stamp.preprocessing.slides.review_marks import NOT_TISSUE, gathered, not_tissue

INK, GLASS = 1, 4  # bits in the review's masks
CORRECTIONS_FORMAT = 1
JUDGED = ("kept", "too little tissue")
EDGE_PX = 2
"""Pixels this close outside a mark aren't learned from or scored: nobody draws that exactly."""
THRESHOLD = 0.5
"""Fixed beforehand. Choosing it on the scored tiles would flatter the model."""


@dataclass
class Tiles:
    """The checked tiles, in the same order everywhere."""

    names: list[tuple[str, int, int]]
    """slide, column, row"""
    raw: np.ndarray
    truth: np.ndarray
    kinds: np.ndarray
    """The marks as drawn: which kind of not tissue, see `review_marks`."""
    rules: np.ndarray
    glass: np.ndarray
    judged: np.ndarray
    """Whether the tile is kept or dropped for how much tissue it has."""
    least: np.ndarray
    """The share of tissue a tile needs."""
    patient: np.ndarray
    hospital: np.ndarray

    def __post_init__(self) -> None:
        kernel = np.ones((2 * EDGE_PX + 1,) * 2, np.uint8)
        self.edge = (
            np.stack([cv2.dilate(t.astype(np.uint8), kernel) > 0 for t in self.truth])
            & ~self.truth
        )
        self.has_marks = self.truth.any((1, 2))


def read_slide(
    folder: Path, reviews: Path, wsis: dict[str, Path], notes: list[str]
) -> list[dict]:
    """The checked tiles of one slide."""
    marked = sorted(folder.glob("*_*.png"))
    if not marked:
        return []
    name, review = folder.name, reviews / folder.name

    def skip(why: str) -> list[dict]:
        notes.append(f"{name}: {len(marked)} tiles skipped, {why}")
        return []

    corrections = json.loads((folder / "corrections.json").read_text())
    if corrections["format"] != CORRECTIONS_FORMAT:
        return skip(f"unknown format {corrections['format']}")
    if not (review / "manifest.json").exists():
        return skip(f"it has no review in {reviews}")
    if name not in wsis:
        return skip("the slide was not found")
    manifest = json.loads((review / "manifest.json").read_text())
    size = tuple(manifest[k] for k in ("width", "height", "tile_px"))
    if size != tuple(corrections[k] for k in ("width", "height", "tile_px")):
        return skip("its review has another size or tile grid")
    with (review / "tiles.csv").open() as file:
        info = {f"{r['col']}_{r['row']}": r for r in csv.DictReader(file)}
    found = []
    with openslide.open_slide(wsis[name]) as slide, ZipFile(review / "masks.zip") as zf:
        if slide.dimensions != size[:2]:
            return skip("the slide has another size than its review")
        names = set(zf.namelist())
        for path in marked:
            marks = np.asarray(Image.open(path))
            if path.name not in names:
                notes.append(f"{name} {path.stem}: skipped, no image in the review")
                continue
            bits = np.asarray(Image.open(io.BytesIO(zf.read(path.name))))
            if marks.shape != bits.shape:
                notes.append(
                    f"{name} {path.stem}: skipped, the marks have another size"
                )
                continue
            tile = info[path.stem]
            # The tile as the rules see it, see `rules_size.rules_copy`
            region = slide.read_region(
                (int(tile["x"]), int(tile["y"])), 0, (size[2], size[2])
            )
            jpg = io.BytesIO()
            region.convert("RGB").resize(marks.shape[::-1], Image.BICUBIC).save(
                jpg, "JPEG"
            )
            least = manifest["filters"].get("min_tissue_after_masking")
            found.append(
                {
                    "name": (name, int(tile["col"]), int(tile["row"])),
                    "raw": np.asarray(Image.open(jpg)),
                    "truth": not_tissue(marks),
                    "kinds": marks,
                    "rules": (bits & INK) > 0,
                    "glass": (bits & GLASS) > 0,
                    "judged": least is not None and tile["status"] in JUDGED,
                    "least": least or 0.0,
                }
            )
    return found


def read_tiles(
    reviews: Path,
    corrections: Path,
    wsi_dir: Path,
    clinical: tuple[Path, ClinicalColumns] | None,
    notes: list[str],
) -> Tiles:
    wsis = find_wsis(wsi_dir)
    folders = [f.parent for f in sorted(corrections.glob("*/corrections.json"))]
    with ThreadPoolExecutor(8) as pool:
        found = [
            tile
            for tiles in pool.map(
                lambda f: read_slide(f, reviews, wsis, notes), folders
            )
            for tile in tiles
        ]
    if not found:
        raise SystemExit("\n".join([f"No checked tiles in {corrections}", *notes]))
    if len({t["truth"].shape for t in found}) > 1:
        raise SystemExit(
            "The marks have different sizes. Make the reviews the same way."
        )
    if any(side % 32 for side in found[0]["truth"].shape):
        raise SystemExit(
            f"Tiles of {found[0]['truth'].shape} px: must be a multiple of 32"
        )

    slides = [t["name"][0] for t in found]
    patients, hospitals = {}, {}
    if clinical is not None:
        table = load_clinical_table(*clinical).set_index("slide_id")
        patients, hospitals = table["group_key"].to_dict(), table["hospital"].to_dict()
        missing = sorted(set(slides) - set(patients))
        if missing:
            # Its patient may be in another fold too, which would flatter the model
            raise SystemExit(f"Not in the clinical table: {', '.join(missing)}")
    else:
        notes.append("No clinical table: every slide counts as another patient.")
    stack = lambda key: np.stack([t[key] for t in found])  # noqa: E731
    return Tiles(
        names=[t["name"] for t in found],
        **{
            k: stack(k)
            for k in ("raw", "truth", "kinds", "rules", "glass", "judged", "least")
        },
        patient=np.array([patients.get(s, s) for s in slides]),
        hospital=np.array([hospitals.get(s, "") for s in slides]),
    )


def augment(
    x: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Other places, sizes, scanners and stains. Hues move little: they tell red ink
    from blood."""
    n, device = len(x), x.device
    uniform = lambda low, high, *shape: (  # noqa: E731
        torch.rand(n, *shape, device=device) * (high - low) + low
    )
    angle = torch.randint(4, (n,), device=device) * torch.pi / 2 + uniform(-0.3, 0.3)
    scale, flip = uniform(0.7, 1.2), torch.randint(2, (n,), device=device) * 2 - 1
    cos, sin = angle.cos() * scale, angle.sin() * scale
    move = uniform(-0.2, 0.2, 2)
    theta = torch.stack(
        [
            torch.stack([cos * flip, -sin, move[:, 0]], 1),
            torch.stack([sin * flip, cos, move[:, 1]], 1),
        ],
        1,
    )
    grid = F.affine_grid(theta, [n, 1, *x.shape[-2:]], align_corners=False)
    options = {"grid": grid, "padding_mode": "reflection", "align_corners": False}
    x = F.grid_sample(x, **options).clamp(0, 1)
    both = F.grid_sample(
        torch.stack([truth, valid], 1).float(), mode="nearest", **options
    )
    # A power is a stronger or weaker stain; glass stays bright
    x = x.clamp_min(1 / 255) ** (
        uniform(0.7, 1.4, 1, 1, 1) * uniform(0.9, 1.1, 3, 1, 1)
    )
    x = x * uniform(0.92, 1.05, 1, 1, 1)
    blurred = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    x = torch.where(uniform(0, 1, 1, 1, 1) < 0.2, blurred, x)
    x = x + torch.randn_like(x) * uniform(0, 0.02, 1, 1, 1)
    return x.clamp(0, 1), both[:, 0], both[:, 1]


def train(
    tiles: Tiles,
    use: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    pretrained: bool,
    device: str,
    seed: int,
) -> InkModel:
    """A model trained on the tiles with these indices, for a fixed number of steps: there
    is no tuning on held-out tiles."""
    torch.manual_seed(seed)
    model = InkModel(pretrained=pretrained).to(device)
    # Channels last is a good deal faster on a GPU
    model = model.to(memory_format=torch.channels_last)
    x = to_input(tiles.raw[use], device)
    truth = torch.from_numpy(tiles.truth[use]).to(device)
    valid = torch.from_numpy(~tiles.edge[use]).to(device)
    # Half of what it sees has marks, and every slide counts the same within its half
    slides = np.array([name[0] for name in tiles.names])[use]
    weights = np.zeros(len(use))
    for marked in (True, False):
        half = tiles.has_marks[use] == marked
        for slide in np.unique(slides[half]):
            here = half & (slides == slide)
            weights[here] = 1 / here.sum() / len(np.unique(slides[half]))
    weights = torch.from_numpy(weights).to(device)

    encoder = list(model.encoder.parameters())
    known = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if id(p) not in known]
    rates = [3e-4, 2e-3]
    optimiser = torch.optim.AdamW(
        [{"params": encoder}, {"params": rest}], lr=1e-3, weight_decay=1e-2, fused=True
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=rates, total_steps=steps, pct_start=0.2
    )
    model.train()
    for _ in range(steps):
        chosen = torch.multinomial(weights, batch_size, replacement=True)
        batch, target, mask = augment(x[chosen], truth[chosen], valid[chosen])
        batch = batch.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            logits = model(batch)
        logits = logits.float()
        entropy = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        share = logits.sigmoid() * mask
        overlap = 2 * (share * target).sum() + 1
        dice = 1 - overlap / (share.sum() + (target * mask).sum() + 1)
        loss = (entropy * mask).sum() / mask.sum() + dice
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
    return model.eval()


def held_out(tiles: Tiles, folds: list[np.ndarray], options: dict) -> np.ndarray:
    """The marks of every tile by a model that was not trained on its fold."""
    marks = np.zeros_like(tiles.truth)
    for i, fold in enumerate(folds):
        started = time.perf_counter()
        rest = np.setdiff1d(np.arange(len(tiles.names)), fold)
        model = train(tiles, rest, seed=i, **options)
        marks[fold] = ink_probability(model, tiles.raw[fold]) > THRESHOLD
        print(
            f"  {i + 1} of {len(folds)}: trained on {len(rest)} tiles, marked {len(fold)}"
            f" ({time.perf_counter() - started:.0f} s)",
            flush=True,
        )
    return marks


def count(tiles: Tiles, marks: np.ndarray) -> dict[str, np.ndarray]:
    """Per tile, in pixels. Marks on glass don't count as wrong: glass becomes white anyway."""
    tissue = ~tiles.truth & ~tiles.glass & ~tiles.edge
    left = lambda m: (~m & ~tiles.glass).mean((1, 2)) >= tiles.least  # noqa: E731
    return {
        "should": tiles.truth.sum((1, 2)),
        "missed": (tiles.truth & ~marks).sum((1, 2)),
        "tissue": tissue.sum((1, 2)),
        "extra": (tissue & marks).sum((1, 2)),
        "decision": tiles.judged & (left(marks) != left(tiles.truth)),
    }


def shares(counts: dict[str, np.ndarray], use=slice(None)) -> tuple[float, float]:
    """The share of what should be marked that is missed, and of tissue that is marked."""
    total = {k: v[use].sum() for k, v in counts.items()}
    return (
        float(total["missed"] / max(total["should"], 1)),
        float(total["extra"] / max(total["tissue"], 1)),
    )


def differences(rules: dict, model: dict, patient: np.ndarray) -> np.ndarray:
    """95% ranges of model minus rules for both `shares`, drawing patients, not tiles:
    tiles of a patient are alike. (2, 2): which share, low and high."""
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(patient == p) for p in np.unique(patient)]
    drawn = []
    for _ in range(2000):
        picks = rng.integers(len(members), size=len(members))
        use = np.concatenate([members[i] for i in picks])
        drawn.append(np.subtract(shares(model, use), shares(rules, use)))
    return np.percentile(drawn, [2.5, 97.5], axis=0).T


def verdict(low: float, high: float) -> str:
    return "model better" if high < 0 else "rules better" if low > 0 else "can't tell"


def compare(title: str, tiles: Tiles, marks: np.ndarray, per: np.ndarray) -> list[str]:
    """The part of the report about one test. `per`: what to list one by one."""
    rules, model = count(tiles, tiles.rules), count(tiles, marks)
    ranges = differences(rules, model, tiles.patient)
    lines = [title, "", f"{'':<34}{'rules':>8}{'model':>8}   model minus rules, 95%"]
    for i, text in enumerate(
        ("Not tissue that is missed", "Tissue that is masked by mistake")
    ):
        a, b = shares(rules)[i], shares(model)[i]
        low, high = ranges[i]
        lines.append(
            f"{text:<34}{a:>8.1%}{b:>8.1%}   {low:+.1%} to {high:+.1%}: {verdict(low, high)}"
        )
    lines.append(
        f"{'Tiles wrongly kept or dropped':<34}{rules['decision'].sum():>8}"
        f"{model['decision'].sum():>8}   of {tiles.judged.sum()}"
    )
    lines += [
        "",
        f"{'':<18}{'tiles':>6}{'missed: rules':>15}{'model':>8}{'by mistake: rules':>20}{'model':>8}",
    ]
    for value in np.unique(per):
        use = per == value
        a, b = shares(rules, use), shares(model, use)
        missed = (
            f"{a[0]:>15.1%}{b[0]:>8.1%}"
            if rules["should"][use].any()
            else f"{'no marks':>15}{'':>8}"
        )
        lines.append(f"{value:<18}{use.sum():>6}{missed}{a[1]:>20.2%}{b[1]:>8.2%}")
    painted = {name: tiles.kinds == value for name, value in NOT_TISSUE.items()}
    if any(there.any() for name, there in painted.items() if name != "other"):
        lines += ["", f"{'Missed, by kind':<18}{'tiles':>6}{'rules':>15}{'model':>8}"]
        for name, there in painted.items():
            if there.any():
                lines.append(
                    f"{name:<18}{there.any((1, 2)).sum():>6}"
                    f"{(there & ~tiles.rules).sum() / there.sum():>15.1%}"
                    f"{(there & ~marks).sum() / there.sum():>8.1%}"
                )
    return [*lines, ""]


def sheet(tiles: Tiles, marks: np.ndarray, path: Path, rows: int = 40) -> None:
    """The tiles with the most wrong pixels: raw, and with each set of marks in yellow."""
    counts = count(tiles, marks)
    wrong = counts["missed"] + counts["extra"]
    worst = np.argsort(-wrong, kind="stable")[:rows]
    worst = worst[wrong[worst] > 0]
    if not len(worst):
        return
    px, top = tiles.truth.shape[1], 18
    out = Image.new("RGB", (4 * (px + 6), len(worst) * (px + top + 6)), "white")
    draw = ImageDraw.Draw(out)
    for row, i in enumerate(worst):
        y = row * (px + top + 6)
        slide, col, line = tiles.names[i]
        titles = (f"{slide}  {col}, {line}", "your marks", "rules", "model")
        for column, mask in enumerate((None, tiles.truth[i], tiles.rules[i], marks[i])):
            picture = tiles.raw[i].copy()
            if mask is not None:
                picture[mask] = picture[mask] * 0.35 + np.array([255, 225, 0]) * 0.65
            x = column * (px + 6)
            draw.text((x + 2, y + 3), titles[column], fill="black")
            out.paste(Image.fromarray(picture), (x, y + top))
    out.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, default=Path.home() / "tile-reviews")
    parser.add_argument(
        "--corrections", type=Path, help="default: the marks in <reviews>"
    )
    parser.add_argument("--wsi-dir", type=Path, help="default: the config's")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--steps", type=int, default=600, help="training steps per model"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="don't start from weights learned on photos (downloaded once)",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    torch.set_flush_denormal(True)  # tiny numbers are slow on a CPU
    torch.set_num_threads(min(8, torch.get_num_threads()))  # more only get in the way
    config = yaml.safe_load(args.config.read_text())
    pipeline = config["pipeline"]
    table = Path(pipeline["clinical_table"])
    clinical = None
    if table.is_file():
        clinical = (table, ClinicalColumns(**(pipeline.get("columns") or {})))
    notes: list[str] = []
    with gathered(args.reviews, args.corrections) as (reviews, corrections):
        tiles = read_tiles(
            reviews,
            corrections,
            args.wsi_dir or Path(config["preprocessing"]["wsi_dir"]),
            clinical,
            notes,
        )
    with_marks = np.unique(tiles.patient[tiles.has_marks])
    print(
        f"{len(tiles.names)} checked tiles of {len(np.unique(tiles.patient))} patients; "
        f"{tiles.has_marks.sum()} tiles of {len(with_marks)} patients have marks",
        flush=True,
    )
    if len(with_marks) < 2:
        raise SystemExit(
            "Needs tiles with marks from at least 2 patients to test anything."
        )
    if tiles.has_marks.all():
        notes.append(
            "Every tile has marks. Check some without any too (press Enter on good tiles"
            " with blood or dark tissue), or the model learns to mark too much."
        )
    if len(with_marks) < 10:
        notes.append(
            f"Marks from only {len(with_marks)} patients: too few to rely on the result."
        )

    options = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "pretrained": not args.from_scratch,
        "device": args.device,
    }
    n_folds = min(args.folds, len(with_marks))
    print(f"Test 1, new patients: {n_folds} models", flush=True)
    splitter = StratifiedGroupKFold(n_folds, shuffle=True, random_state=0)
    folds = [
        fold
        for _, fold in splitter.split(tiles.names, tiles.has_marks, tiles.patient)
        if len(fold)
    ]
    by_patient = held_out(tiles, folds, options)
    slides = np.array([name[0] for name in tiles.names])
    lines = [
        f"{len(tiles.names)} checked tiles, {tiles.has_marks.sum()} with marks, of "
        f"{len(np.unique(tiles.patient))} patients ({len(with_marks)} with marks)",
        "",
        *compare("NEW PATIENTS", tiles, by_patient, slides),
    ]
    hospitals = np.unique(tiles.hospital[tiles.has_marks])
    if len(hospitals) > 1:
        print(
            f"Test 2, new hospitals: {len(np.unique(tiles.hospital))} models",
            flush=True,
        )
        folds = [np.flatnonzero(tiles.hospital == h) for h in np.unique(tiles.hospital)]
        by_hospital = held_out(tiles, folds, options)
        lines += compare("NEW HOSPITALS", tiles, by_hospital, tiles.hospital)
    else:
        lines += [
            "NEW HOSPITALS: not tested, needs marks from more than one hospital.",
            "",
        ]
    lines += [
        "You chose these tiles, so these aren't the rates over all tiles. The marks start as",
        "the rules' marks, so anything wrong you left in them counts in favour of the rules.",
    ]
    if notes:
        lines += ["", "NOTES", *sorted(notes)]

    print("The model to use, trained on everything", flush=True)
    model = train(tiles, np.arange(len(tiles.names)), seed=0, **options)
    out = args.reviews / "ink_model" / time.strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    save_ink_model(
        model,
        out / "model.pt",
        {
            "threshold": THRESHOLD,
            "tile_px": int(tiles.truth.shape[1]),
            "tiles": len(tiles.names),
            "patients": len(np.unique(tiles.patient)),
            "steps": args.steps,
        },
    )
    sheet(tiles, by_patient, out / "worst_tiles.png")
    rules, new = count(tiles, tiles.rules), count(tiles, by_patient)
    with (out / "tiles.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["slide", "col", "row", "hospital", "should_be_marked_px", "tissue_px"]
            + [f"{who}_{what}" for who in ("rules", "model")
               for what in ("missed_px", "extra_px", "wrong_decision")]
        )  # fmt: skip
        for i, name in enumerate(tiles.names):
            row = [*name, tiles.hospital[i], rules["should"][i], rules["tissue"][i]]
            for counts in (rules, new):
                row += [
                    counts["missed"][i],
                    counts["extra"][i],
                    int(counts["decision"][i]),
                ]
            writer.writerow(row)
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print(f"\n{text}\n\nSaved in {out}")


if __name__ == "__main__":
    main()
