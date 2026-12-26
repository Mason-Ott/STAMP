"""The corrected marks drawn in QuPath's Tile review tab: what their values mean, and where
they are."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

# Values in the marks, as in the extension's Corrections.java. 0 is tissue.
OTHER, BLOOD, BLACK_PEN, COLOURED_PEN, FOLD = 1, 2, 3, 4, 5
NOT_TISSUE = {
    "black pen": BLACK_PEN,
    "coloured pen": COLOURED_PEN,
    "fold": FOLD,
    "other": OTHER,
}
"""The kinds that are masked, by name. `other` is also what the rules mark."""


def not_tissue(marks: np.ndarray) -> np.ndarray:
    """Where the marks are of a kind that is masked."""
    return np.isin(marks, list(NOT_TISSUE.values()))


@contextmanager
def gathered(reviews: Path, corrections: Path | None) -> Iterator[tuple[Path, Path]]:
    """The folders of the reviews and of the marks, each with one folder per slide.

    QuPath keeps a slide either as loose files with its marks in corrections/<slide>/, or
    as <slide>/tiling.zip and <slide>/my-work.zip. Zipped slides are unpacked to a
    temporary folder. `corrections` defaults to the marks in `reviews`, of either kind.
    """
    marks: dict[str, Path] = {}
    root = corrections or reviews
    patterns = ["*/corrections.json", "*/my-work.zip"]
    if corrections is None:
        patterns.insert(0, "corrections/*/corrections.json")
    for pattern in patterns:  # later ones win, as in QuPath
        for file in sorted(root.glob(pattern)):
            name = file.parent.name
            marks[name] = file if file.suffix == ".zip" else file.parent
    zipped = any(p.is_file() for p in marks.values()) or any(
        reviews.glob("*/tiling.zip")
    )
    if not zipped:
        yield reviews, corrections or reviews / "corrections"
        return
    with TemporaryDirectory() as temp:
        to = Path(temp)
        (to / "reviews").mkdir()
        (to / "corrections").mkdir()
        for name, source in marks.items():
            target = to / "corrections" / name
            if source.is_file():
                with ZipFile(source) as zf:
                    if "corrections.json" not in zf.namelist():
                        continue
                    zf.extractall(target)
            else:
                target.symlink_to(source.resolve(), target_is_directory=True)
            _unpack_review(reviews / name, to / "reviews" / name)
        yield to / "reviews", to / "corrections"


def _unpack_review(folder: Path, to: Path) -> None:
    """The files of a review that the scripts read, if there is a review."""
    files = ("manifest.json", "tiles.csv", "masks.zip")
    if (folder / "manifest.json").exists():
        to.mkdir()
        for name in files:
            copyfile(folder / name, to / name)
    elif (folder / "tiling.zip").exists():
        to.mkdir()
        with ZipFile(folder / "tiling.zip") as zf:
            for name in files[:2]:
                (to / name).write_bytes(zf.read(name))
            with ZipFile(to / "masks.zip", "w") as masks:
                for entry in zf.namelist():
                    if entry.startswith("masks/"):
                        masks.writestr(entry.removeprefix("masks/"), zf.read(entry))
