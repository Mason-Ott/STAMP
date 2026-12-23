"""Save what stain normalisation takes from a reference image, so other computers don't
need the image.

    python scripts/save_stain_reference.py /path/to/stain_reference_LNM_A0114.png

Writes src/stamp/preprocessing/stain_references/<image name>.json: Macenko's two stain
colours and their strengths, no pixels. Commit that file. Where the image in
`pipeline.stain.reference` doesn't exist, the file with the same name is used.
"""

import argparse
from pathlib import Path

from PIL import Image

from stamp.preprocessing.stain import SAVED_REFERENCES, Macenko


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--name", help="name of the original, if the file has another")
    parser.add_argument(
        "--approximate",
        action="store_true",
        help="the image is a compressed copy: use the result for reviews, not for runs",
    )
    args = parser.parse_args()
    out = SAVED_REFERENCES / f"{args.name or args.image.stem}.json"
    out.parent.mkdir(exist_ok=True)
    reference = Macenko(Image.open(args.image).convert("RGB"))
    reference.save(out, source=args.image.name, exact=not args.approximate)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
