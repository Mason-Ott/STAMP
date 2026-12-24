"""Stain normalisation: recolour a tile to match a reference tile.

Applied to the tile images just before feature extraction (`steps/extract.py`),
so the tile cache stays raw and shared. Tile *filtering* (`steps/filtering.py`)
happens before; a normaliser only ever sees tiles that passed it.

A normaliser is fit once on a reference image and then called on tiles, optionally
with `valid`, a height x width bool array: only the True pixels are used to
estimate the tile's stain (or colour statistics) and to recolour it, the others
(masked background) are ignored and come back unspecified, for the caller to
overwrite. If it can't normalise a tile (e.g. Macenko needs enough stained pixels
to estimate the stain colours) it raises `StainFailure`, and the caller uses the
raw tile and counts it.
"""

import json
from functools import lru_cache
from pathlib import Path
from collections.abc import Callable
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from stamp.preprocessing.slides.filters import background_mask

StainMethod = Literal["none", "macenko", "reinhard"]

MIN_STAINED_FRACTION = 0.02
"""Macenko estimates the stain colours from the pixels that aren't (nearly) white.
A tile with fewer than this share of such pixels is left alone."""

_TRANSMITTED_LIGHT = 240
_OD_THRESHOLD = 0.15  # torchstain's defaults (Io, beta)
_OPTICAL_DENSITY = -np.log((np.arange(256) + 1) / _TRANSMITTED_LIGHT).astype(np.float32)
"""For each value a channel can have."""


SAVED_REFERENCES = Path(__file__).parent / "stain_references"
"""What Macenko takes from a reference image, as small JSON files made by
`scripts/save_stain_reference.py`, so a computer doesn't need the image itself."""


def find_reference(path: Path, *, allow_approximate: bool = False) -> Path:
    """The reference image at `path`, or if it isn't on this computer, the saved numbers
    of the image with that name. Numbers marked as not exact (taken from a compressed
    copy of the image) are only good for looking at, so they need `allow_approximate`.
    Returns `path` itself if there is neither."""
    saved = SAVED_REFERENCES / f"{path.stem}.json"
    if path.is_file() or not saved.is_file():
        return path
    if not allow_approximate and not json.loads(saved.read_text())["exact"]:
        return path
    return saved


class StainFailure(Exception):
    """The tile can't be normalised; use it as it is."""


StainNormaliser = Callable[..., Image.Image]
"""(tile, valid=None) -> recoloured tile; raises `StainFailure` if it can't."""

MIN_VALID_PIXELS = 100
"""With a `valid` mask, a tile needs at least this many valid pixels."""


class Macenko:
    """Macenko et al., ISBI 2009, as implemented by `torchstain`."""

    def __init__(
        self, reference: Image.Image, valid: np.ndarray | None = None
    ) -> None:
        try:
            from torchstain.torch.normalizers import TorchMacenkoNormalizer
        except ImportError as error:
            raise ImportError(
                "stain normalisation needs torchstain: install STAMP with "
                "the 'stain' extra"
            ) from error

        self._normalizer = TorchMacenkoNormalizer()
        reference = _valid_pixels(reference, valid)
        reference_tensor = _to_tensor(reference)
        if _stained_fraction(reference) < MIN_STAINED_FRACTION:
            raise ValueError("the stain reference image has almost no stained pixels")
        self._normalizer.fit(reference_tensor, Io=_TRANSMITTED_LIGHT)

    def save(self, path: Path, *, source: str, exact: bool) -> None:
        """Write what the fit took from the reference image: no pixels, 8 numbers."""
        values = {
            "method": "macenko",
            "source": source,
            "exact": exact,
            "stain_vectors": self._normalizer.HERef.tolist(),
            "max_concentration": self._normalizer.maxCRef.tolist(),
        }
        path.write_text(json.dumps(values, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Macenko":
        """The normaliser `save` wrote."""
        values = json.loads(path.read_text())
        return cls.from_values(values["stain_vectors"], values["max_concentration"])

    @classmethod
    def from_values(cls, stain_vectors, max_concentration) -> "Macenko":
        """The normaliser with these target stains: `stain_vectors` 3 x 2 (optical
        density in R, G, B of haematoxylin, then eosin), `max_concentration` 2 values."""
        import torch
        from torchstain.torch.normalizers import TorchMacenkoNormalizer

        normaliser = cls.__new__(cls)
        normaliser._normalizer = TorchMacenkoNormalizer()
        normaliser._normalizer.HERef = torch.tensor(stain_vectors, dtype=torch.float32)
        normaliser._normalizer.maxCRef = torch.tensor(
            max_concentration, dtype=torch.float32
        )
        return normaliser

    def __call__(
        self, tile: Image.Image, valid: np.ndarray | None = None
    ) -> Image.Image:
        pixels = _valid_pixels(tile, valid)
        if _stained_fraction(pixels) < MIN_STAINED_FRACTION:
            raise StainFailure("too few stained pixels")
        try:
            normalised, _, _ = self._normalizer.normalize(
                _to_tensor(pixels), Io=_TRANSMITTED_LIGHT, stains=False
            )
        except (RuntimeError, ValueError) as error:  # degenerate stain estimate
            raise StainFailure(str(error)) from error
        result = normalised.numpy()
        if not np.isfinite(result).all():
            raise StainFailure("non-finite result")
        return _put_back(tile, valid, result.clip(0, 255).astype(np.uint8))


class Reinhard:
    """Reinhard et al., 2001: match the mean and standard deviation of each LAB
    channel to the reference's, as implemented by `torchstain`. Simpler and faster
    than Macenko, but it works on the whole tile's statistics, not on stains."""

    MIN_STD = 1.0
    """A tile whose pixel values barely vary can't be standardised."""

    def __init__(
        self, reference: Image.Image, valid: np.ndarray | None = None
    ) -> None:
        try:
            from torchstain.torch.normalizers import TorchReinhardNormalizer
        except ImportError as error:
            raise ImportError(
                "stain normalisation needs torchstain: install STAMP with "
                "the 'stain' extra"
            ) from error

        self._normalizer = TorchReinhardNormalizer()
        self._normalizer.fit(_to_tensor(_valid_pixels(reference, valid)))

    def __call__(
        self, tile: Image.Image, valid: np.ndarray | None = None
    ) -> Image.Image:
        pixels = _valid_pixels(tile, valid)
        channels = np.asarray(pixels).reshape(-1, 3)
        if channels.std(axis=0).min() < self.MIN_STD:
            raise StainFailure("tile has no colour variation")
        try:
            normalised = self._normalizer.normalize(_to_tensor(pixels))
        except (RuntimeError, ValueError) as error:
            raise StainFailure(str(error)) from error
        # torchstain returns height x width x channels, uint8
        return _put_back(tile, valid, normalised.numpy())


@lru_cache(maxsize=4)
def load_normaliser(
    method: StainMethod,
    reference: Path,
    background: tuple[int, int] | tuple[int, int, bool] | None = None,
) -> StainNormaliser:
    """The normaliser for `method`, fit on the image at `reference` (cached, so a
    step that runs for many patients fits it once). With `background` =
    (cutoff, hole_px), as for `background_mask`: the reference's glass pixels are
    left out of the fit too, like the masked pixels of every tile later."""
    if method not in ("macenko", "reinhard"):
        raise ValueError(f"no stain normaliser for method {method!r}")
    reference = find_reference(reference)
    if reference.suffix == ".json":
        if method != "macenko" or background is not None:
            raise ValueError(
                f"{reference.name} only has the numbers for macenko fitted on the whole "
                "reference (no mask_background or stain_tissue_only): use the image"
            )
        return Macenko.load(reference)
    image = Image.open(reference).convert("RGB")
    valid = None if background is None else ~background_mask(image, *background)
    return (Macenko if method == "macenko" else Reinhard)(image, valid)


def _valid_pixels(tile: Image.Image, valid: np.ndarray | None) -> Image.Image:
    """The tile, or with `valid`: just its valid pixels as a one-pixel-wide image
    (the normalisers treat every pixel alone and take their statistics over all of
    them, so the others never enter the estimate)."""
    rgb = tile.convert("RGB")
    if valid is None:
        return rgb
    if valid.shape != (rgb.height, rgb.width):
        raise ValueError(f"mask {valid.shape} doesn't fit a {rgb.size} tile")
    if int(valid.sum()) < MIN_VALID_PIXELS:
        raise StainFailure("too few tissue pixels")
    return Image.fromarray(np.asarray(rgb)[valid][:, None, :], mode="RGB")


def _put_back(
    tile: Image.Image, valid: np.ndarray | None, result: np.ndarray
) -> Image.Image:
    """The normalised pixels in their place in the tile (the others as they were)."""
    if valid is None:
        return Image.fromarray(result, mode="RGB")
    out = np.asarray(tile.convert("RGB")).copy()
    out[valid] = result.reshape(-1, 3)
    return Image.fromarray(out, mode="RGB")


def _to_tensor(image: Image.Image):
    import torch

    return torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2, 0, 1)


def _stained_fraction(image: Image.Image) -> float:
    """Share of the image's pixels dark enough to carry stain (optical density above the
    threshold in every channel), as Macenko counts them."""
    pixels = np.asarray(image.convert("RGB")).reshape(-1, 3).astype(np.float32)
    density = -np.log((pixels + 1) / _TRANSMITTED_LIGHT)
    return float((~(density < _OD_THRESHOLD).any(axis=1)).mean())


# Stain estimated once per slide

MIN_RBC_PIXELS = 2000
"""A slide (or reference) needs this many red blood cell pixels to normalise them."""

_MAX_PIXELS_PER_TILE = 1500
_MAX_RBC_PIXELS_PER_TILE = 1500


def _optical_density(pixels: np.ndarray) -> np.ndarray:
    return -np.log((pixels.astype(np.float32) + 1) / _TRANSMITTED_LIGHT)


class RbcColour:
    """Per-channel optical density mean and standard deviation of red blood cell
    pixels. `RbcColour.map` shifts one slide's to a reference's (a Reinhard-style
    match: blood is one colour, so no stain vectors are needed)."""

    def __init__(self, pixels: np.ndarray) -> None:
        od = _optical_density(pixels)
        self.mean = od.mean(0)
        self.std = od.std(0) + 1e-3

    @classmethod
    def from_image(cls, image: Image.Image) -> "RbcColour":
        from stamp.preprocessing.slides.filters import rbc_pixels

        rgb = np.asarray(image.convert("RGB"))
        pixels = rgb[rbc_pixels(rgb)]
        if len(pixels) < MIN_RBC_PIXELS:
            raise ValueError(
                f"the red blood cell reference has only {len(pixels)} red blood "
                f"cell pixels (needs {MIN_RBC_PIXELS}); give stain.rbc_reference "
                "an image with more blood"
            )
        return cls(pixels)

    def map(self, pixels: np.ndarray, target: "RbcColour") -> np.ndarray:
        od = (_optical_density(pixels) - self.mean) / self.std * target.std + target.mean
        return (_TRANSMITTED_LIGHT * np.exp(-od)).clip(0, 255).astype(np.uint8)


class SlideMacenko:
    """Macenko with the stain vectors and concentration scaling of one slide, found
    once from tissue pixels pooled over many of its tiles, and applied to every tile
    of that slide. A tile's own colours no longer decide how its stains are
    stretched, so blood-rich or single-colour tiles keep their look.

    `rbc`: how red blood cell pixels (see `rbc_pixels`) are treated:
    "include" (no special handling), "exclude_fit" (left out of the stain estimate,
    still recoloured), "raw" (left out and left unchanged), "normalise" (left out
    and recoloured by matching their colour to `rbc_target`). Red spots of fewer than
    `rbc_min_px` pixels are treated as tissue, and gaps narrower than `rbc_fill_px`
    between the rest as blood."""

    def __init__(
        self,
        reference: Macenko,
        tissue_pixels: np.ndarray,
        rbc: str,
        slide_rbc_pixels: np.ndarray | None = None,
        rbc_target: RbcColour | None = None,
        rbc_min_px: int = 0,
        rbc_fill_px: int = 0,
    ) -> None:
        import torch

        self._reference = reference._normalizer
        compute = self._reference._TorchMacenkoNormalizer__compute_matrices
        image = torch.from_numpy(tissue_pixels[:, None, :].copy()).permute(2, 0, 1)
        self.stain_vectors, _, self.max_concentration = compute(
            image, _TRANSMITTED_LIGHT, 1, _OD_THRESHOLD
        )
        # Optical density to stain concentrations, scaled, and back with the reference's
        # stain colours: all linear, so one 3 x 3 matrix for the whole slide
        scale = self._reference.maxCRef / self.max_concentration
        self._recolour = (
            self._reference.HERef.double().numpy()
            * scale.double().numpy()
            @ np.linalg.pinv(self.stain_vectors.double().numpy())
        ).astype(np.float32)
        self.rbc = rbc
        self.rbc_min_px = rbc_min_px
        self.rbc_fill_px = rbc_fill_px
        self.rbc_map: tuple[RbcColour, RbcColour] | None = None
        if (
            rbc == "normalise"
            and rbc_target is not None
            and slide_rbc_pixels is not None
            and len(slide_rbc_pixels) >= MIN_RBC_PIXELS
        ):
            self.rbc_map = (RbcColour(slide_rbc_pixels), rbc_target)
        self.n_tissue_pixels = len(tissue_pixels)
        self.n_rbc_pixels = 0 if slide_rbc_pixels is None else len(slide_rbc_pixels)

    def __call__(
        self, tile: Image.Image, valid: np.ndarray | None = None
    ) -> Image.Image:
        from stamp.preprocessing.slides.filters import rbc_pixels
        from stamp.preprocessing.slides.rules_size import enlarge, rules_copy

        rgb = np.asarray(tile.convert("RGB"))
        mask = np.ones(rgb.shape[:2], bool) if valid is None else valid.copy()
        blood = np.zeros_like(mask)
        if self.rbc in ("raw", "normalise"):
            small = rules_copy(tile)
            blood = enlarge(
                rbc_pixels(small, self.rbc_min_px, self.rbc_fill_px), tile.size
            ) & mask
            mask &= ~blood
        if mask.sum() == 0 and not blood.any():
            raise StainFailure("no pixels to normalise")
        out = rgb.copy()
        if mask.any():
            if not np.isfinite(self._recolour).all():
                raise StainFailure("non-finite result")
            density = cv2.transform(cv2.LUT(rgb, _OPTICAL_DENSITY), self._recolour)
            result = np.minimum(_TRANSMITTED_LIGHT * cv2.exp(-density), 255)
            out[mask] = result.astype(np.uint8)[mask]
        if blood.any() and self.rbc_map is not None:
            out[blood] = self.rbc_map[0].map(rgb[blood], self.rbc_map[1])
        return Image.fromarray(out, mode="RGB")


def collect_slide_pixels(
    tiles, rbc: str, rbc_min_px: int = 0, rbc_fill_px: int = 0
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pixels to estimate a slide's stain from. `tiles` yields (rgb, unusable),
    `unusable` marking glass, ink etc. Returns the H&E-coloured tissue pixels
    (without red blood cells unless rbc is "include") and the red blood cell pixels."""
    from stamp.preprocessing.slides.filters import he_pixels, rbc_pixels

    rng = np.random.default_rng(0)
    tissue, blood = [], []
    for rgb, unusable in tiles:
        red = rbc_pixels(rgb, rbc_min_px, rbc_fill_px) & ~unusable
        usable = he_pixels(rgb) & ~unusable
        if rbc != "include":
            usable &= ~red
        for pool, mask, cap in (
            (tissue, usable, _MAX_PIXELS_PER_TILE),
            (blood, red, _MAX_RBC_PIXELS_PER_TILE),
        ):
            pixels = rgb[mask]
            if len(pixels) >= 100:
                pool.append(pixels[rng.choice(len(pixels), min(len(pixels), cap), replace=False)])
    if not tissue:
        raise StainFailure("no tissue pixels to estimate the slide's stain from")
    return (
        np.concatenate(tissue),
        np.concatenate(blood) if blood else None,
    )
