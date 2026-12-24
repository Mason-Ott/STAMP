"""Steps `extract` and `extract_slides`: bag of tile positions -> bag with features.

The same code serves both: `extract_slides` runs on per-slide bags,
`extract` on (sampled) patient bags. Tile images are read from STAMP's tile
cache, written by the `tile` step. Repeated tiles (pad_mode: repeat) are only
run through the model once, and zero-padding rows get all-zero features.

What the model sees of a tile (see `prepare_tile`), in this order:
  1. the masks: the background mask, if `mask_background` (glass pixels found on
     the raw tile), and the pen mask, if `pen_mask` (ink found on the whole slide,
     plus black ink per tile). Masked pixels are set to white in the end;
  2. stain normalisation, if any, estimated from and applied to the non-masked
     pixels only. With `stain_scope: slide` the stain is not estimated per tile
     but once per slide (`SlideMacenko`), from tissue pixels pooled over random
     tiles of that slide, with red blood cells handled as `rbc` says;
  3. the masked pixels are set to white.
"""

import dataclasses
import logging
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from stamp.preprocessing.data.bags import Bag, read_bag, write_bag
from stamp.preprocessing.extractor import Extractor
from stamp.preprocessing.slides.filters import (
    background_mask,
)
from stamp.preprocessing.slides.pen_mask import (
    PenMaskRule,
    SlidePenMask,
    ink_mask,
    slide_pen_mask,
)
from stamp.preprocessing.slides.rules_size import enlarge, rules_copy, rules_px
from stamp.preprocessing.slides.tile_quality import white_share
from stamp.preprocessing.slides.tile_cache import TilePosition, TileReader
from stamp.preprocessing.stain import (
    Macenko,
    RbcColour,
    SlideMacenko,
    StainFailure,
    StainMethod,
    StainNormaliser,
    collect_slide_pixels,
    load_normaliser,
)
from stamp.preprocessing.steps.models import Lazy

_logger = logging.getLogger("stamp")


@dataclass(frozen=True)
class ExtractionSettings:
    device: str
    batch_size: int
    num_workers: int
    precision: str = "full"
    """half: run the model in float16 (on a GPU)."""
    stain_method: StainMethod = "none"
    stain_reference: Path | None = None
    """Recolour each tile to match this image before the model sees it."""
    mask_background: bool = False
    """Set the background pixels of each tile to white (see `background_mask`)."""
    background_cutoff: int = 220
    mask_hole_px: int = 200
    mask_outer_only: bool = False
    """Mask only background touching the tile border (see `background_mask`)."""
    stain_tissue_only: bool = False
    """Estimate the stain on tissue pixels only but mask no pixel."""
    pen_mask: PenMaskRule | None = None
    """Set the ink pixels of each tile to white and leave them out of the stain estimate."""
    stain_scope: str = "tile"
    """tile: the stain is estimated on every tile. slide: once per slide (see
    `StainConfig.scope`)."""
    stain_slide_tiles: int = 250
    rbc: str = "include"
    """slide scope: how red blood cells are treated (see `StainConfig.rbc`)."""
    rbc_min_px: int = 0
    """Red spots of fewer pixels than this are tissue, not red blood cells."""
    rbc_fill_px: int = 0
    """Gaps narrower than this between red spots are red blood cells too."""
    rbc_reference: Path | None = None
    """rbc "normalise": the image whose red blood cells are the target colour."""
    max_white: float | None = None
    """Tiles whose prepared image is at least this share near-white become padding rows (see `FiltersConfig.max_white`)."""


def run(
    item: object,
    inputs: list[Path],
    output: Path,
    *,
    extractor: Lazy[Extractor],
    settings: ExtractionSettings,
) -> None:
    """Step entry point. `inputs` holds the bag of tile positions; `item` is unused."""
    (positions_file,) = inputs
    bag = read_bag(positions_file, with_feats=False)
    write_bag(output, extract_features(bag, extractor.get(), settings))


def extract_features(
    bag: Bag, extractor: Extractor, settings: ExtractionSettings
) -> Bag:
    """`bag` with features for every row."""
    rows, lookup = bag.distinct_tiles()
    if len(rows) == 0:
        raise ValueError("bag has no tiles to extract features from")

    locations = _tile_locations(bag, rows)
    distinct_feats, n_stain_failed, blank = _run_model(
        extractor,
        locations,
        settings,
        _slide_pen_masks(locations, bag.tile_size_um, settings),
        bag.tile_size_px,
    )
    if settings.stain_method != "none" and n_stain_failed:
        _logger.warning(
            f"{bag.patient.group_key if bag.patient else bag.slides[0].slide_id}: "
            f"stain normalisation failed for {n_stain_failed} of {len(rows)} tiles; "
            "their raw colours were used"
        )

    feats = np.zeros((len(bag), distinct_feats.shape[1]), dtype=distinct_feats.dtype)
    feats[bag.mask] = distinct_feats[lookup]
    mask = bag.mask
    if settings.max_white is not None and blank.any():
        # tiles that came out (nearly) white are padding rows: not valid, all-zero features
        mask = bag.mask.copy()
        mask[bag.mask] = ~blank[lookup]
        if not mask.any():
            raise ValueError(
                f"every tile is {settings.max_white:.0%} or more white after masking"
            )
        feats[~mask] = 0
        _logger.info(
            f"{bag.patient.group_key if bag.patient else bag.slides[0].slide_id}: "
            f"{int(blank.sum())} of {len(rows)} tiles are {settings.max_white:.0%} or more white after masking and were dropped"
        )
    stain = settings.stain_method if settings.stain_method != "none" else None
    return dataclasses.replace(
        bag,
        mask=mask,
        feats=feats,
        extractor=str(extractor.identifier),
        stain=stain,
        stain_failed=n_stain_failed,
    )


def _slide_pen_masks(
    locations: list[tuple[str, TilePosition]],
    tile_size_um: float,
    settings: ExtractionSettings,
) -> dict[str, SlidePenMask | None]:
    """The colour ink of every slide the tiles come from (found once per slide)."""
    if settings.pen_mask is None or not settings.pen_mask.colour:
        return {}
    return {
        cache_file: slide_pen_mask(cache_file, tile_size_um, settings.pen_mask)
        for cache_file in dict.fromkeys(cache_file for cache_file, _ in locations)
    }


def _normaliser(settings: ExtractionSettings) -> StainNormaliser | None:
    if settings.stain_method == "none":
        return None
    if settings.stain_reference is None:
        raise ValueError("stain normalisation needs a reference image")
    background = (
        (
            settings.background_cutoff,
            settings.mask_hole_px,
            settings.mask_outer_only,
        )
        if settings.mask_background or settings.stain_tissue_only
        else None
    )
    return load_normaliser(settings.stain_method, settings.stain_reference, background)


def prepare_tile(
    tile: Image.Image,
    normaliser: StainNormaliser | None,
    settings: ExtractionSettings,
    ink: np.ndarray | None = None,
) -> tuple[Image.Image, bool]:
    """The tile as the model sees it, and whether it was normalised (False: it could
    not be, and is raw). `ink`: the pixels of the slide's colour ink in this tile, if any,
    at the size of `rules_copy`. See the module docstring for the order of the work."""
    tile = tile.convert("RGB")
    small = rules_copy(tile)
    background = None
    stain_only = None
    if settings.mask_background:
        background = background_mask(
            small,
            settings.background_cutoff,
            settings.mask_hole_px,
            settings.mask_outer_only,
        )
    elif settings.stain_tissue_only:
        stain_only = background_mask(
            small,
            settings.background_cutoff,
            settings.mask_hole_px,
            settings.mask_outer_only,
        )
    if settings.pen_mask is not None:
        found = ink_mask(np.asarray(small), settings.pen_mask, ink)
        if found.any():
            background = found if background is None else background | found
    if background is not None:
        background = enlarge(background, tile.size)
    if stain_only is not None:
        stain_only = enlarge(stain_only, tile.size)
    normalised = True
    if normaliser is not None:
        try:
            tile = (
                normaliser(tile)
                if background is None and stain_only is None
                else normaliser(tile, ~(background if background is not None else stain_only))
            )
        except StainFailure:
            normalised = False

    if background is not None:
        pixels = np.asarray(tile).copy()
        pixels[background] = 255
        tile = Image.fromarray(pixels, mode="RGB")
    return tile, normalised


def _tile_locations(
    bag: Bag, rows: npt.NDArray[np.int64]
) -> list[tuple[str, TilePosition]]:
    """(cache file, position) of each row's tile image."""
    locations = []
    for row in rows:
        slide = bag.slides[bag.slide_idx[row]]
        if slide.cache_file is None:
            raise ValueError(
                f"slide {slide.slide_id} has no tile cache; run the tile step for it"
            )
        x, y = bag.coords_slide[row]
        locations.append((slide.cache_file, (float(x), float(y))))
    return locations


def _run_model(
    extractor: Extractor,
    locations: list[tuple[str, TilePosition]],
    settings: ExtractionSettings,
    pen_masks: dict[str, SlidePenMask | None] | None = None,
    tile_size_px: int = 224,
) -> tuple[npt.NDArray[np.float16], int, npt.NDArray[np.bool_]]:
    """Features for each location, in order, as float16 (as STAMP stores them),
    how many tiles the stain normaliser had to leave raw, and which tiles are
    `max_white` or more white as the model sees them (all False when it is off)."""
    dataset = _TileImages(
        locations,
        extractor.transform,
        _normaliser(settings),
        settings,
        pen_masks=pen_masks,
        tile_size_px=tile_size_px,
        slide_stains=_slide_stains(locations, settings, pen_masks or {}, tile_size_px),
    )
    loader = DataLoader(
        dataset,
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        shuffle=False,
        pin_memory=settings.device.startswith("cuda"),
    )
    half = settings.precision == "half" and settings.device.startswith("cuda")
    batches, blank = [], []
    n_failed = 0
    try:
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.float16, enabled=half),
        ):
            for tiles, normalised, white in loader:
                n_failed += int((~normalised).sum())
                blank.append(white)
                batches.append(extractor.model(tiles.to(settings.device)).half().cpu())
    finally:
        dataset.close()
    feats = torch.cat(batches)
    if half and not torch.isfinite(feats).all():
        raise ValueError(
            "the extractor gives values too large for half precision; "
            "use pipeline.precision: full"
        )
    return feats.numpy(), n_failed, torch.cat(blank).numpy()


class _TileImages(Dataset):
    """Transformed tile images, read from the tile cache and prepared (see
    `prepare_tile`), with a flag that is False for a tile the stain normaliser had
    to leave as it was."""

    def __init__(
        self,
        locations: list[tuple[str, TilePosition]],
        transform,
        normaliser: StainNormaliser | None,
        settings: ExtractionSettings,
        *,
        pen_masks: dict[str, SlidePenMask | None] | None = None,
        tile_size_px: int = 224,
        slide_stains: dict[str, StainNormaliser] | None = None,
    ) -> None:
        self._slide_stains = slide_stains or {}
        self._locations = locations
        self._transform = transform
        self._normaliser = normaliser
        self._settings = settings
        self._pen_masks = pen_masks or {}
        self._rules_px = rules_px(tile_size_px)
        self._reader = TileReader()

    def __len__(self) -> int:
        return len(self._locations)

    def __getitem__(self, index: int):
        cache_file, position = self._locations[index]
        slide_ink = self._pen_masks.get(cache_file)
        ink = (
            None
            if slide_ink is None
            else slide_ink.for_tile(position, self._rules_px)
        )
        tile, normalised = prepare_tile(
            self._reader.read(cache_file, position),
            self._slide_stains.get(cache_file, self._normaliser),
            self._settings,
            ink,
        )
        too_white = (
            self._settings.max_white is not None
            and white_share(tile) >= self._settings.max_white
        )
        return self._transform(tile), normalised, too_white

    def close(self) -> None:
        self._reader.close()


_SLIDE_STAINS: dict[tuple, StainNormaliser] = {}


def _cannot_normalise(tile: Image.Image, valid=None) -> Image.Image:
    raise StainFailure("the slide's stain could not be estimated")


def _slide_stains(
    locations: list[tuple[str, TilePosition]],
    settings: ExtractionSettings,
    pen_masks: dict[str, SlidePenMask | None],
    tile_size_px: int,
) -> dict[str, StainNormaliser]:
    """With `stain_scope: slide`: for each slide the tiles come from, the stain
    normaliser fitted on `stain_slide_tiles` random tiles of the slide (found once
    per process). Glass, ink (the pen mask) and, as `rbc` says, red blood cells are
    left out of the estimate. A slide it fails for gets a normaliser that raises
    `StainFailure`, so its tiles are used raw and counted."""
    if settings.stain_scope != "slide" or settings.stain_method != "macenko":
        return {}
    reference = _normaliser(settings)
    assert isinstance(reference, Macenko)
    target = None
    if settings.rbc == "normalise":
        if settings.rbc_reference is None:
            raise ValueError("rbc normalise needs an rbc_reference")
        target = RbcColour.from_image(Image.open(settings.rbc_reference))
    fitted: dict[str, StainNormaliser] = {}
    for cache_file in dict.fromkeys(cache for cache, _ in locations):
        key = (cache_file, settings)
        if key not in _SLIDE_STAINS:
            try:
                _SLIDE_STAINS[key] = _fit_slide_stain(
                    cache_file, settings, reference, target, pen_masks.get(cache_file), tile_size_px
                )
            except StainFailure as error:
                _logger.warning(f"{cache_file}: {error}; its tiles are not stain normalised")
                _SLIDE_STAINS[key] = _cannot_normalise
        fitted[cache_file] = _SLIDE_STAINS[key]
    return fitted


def _fit_slide_stain(
    cache_file: str,
    settings: ExtractionSettings,
    reference: Macenko,
    target: RbcColour | None,
    slide_ink: SlidePenMask | None,
    tile_size_px: int,
) -> SlideMacenko:
    from stamp.preprocessing.slides.tile_cache import read_tile_positions

    positions = read_tile_positions(Path(cache_file))
    rng = np.random.default_rng(zlib.crc32(cache_file.encode()))
    chosen = rng.choice(
        len(positions), min(settings.stain_slide_tiles, len(positions)), replace=False
    )
    reader = TileReader()
    # Blue and teal are no H&E colours, so `collect_slide_pixels` leaves them out itself
    rule = settings.pen_mask and settings.pen_mask.model_copy(
        update={"blue_teal": False}
    )

    def tiles():
        for index in chosen:
            position = (float(positions[index][0]), float(positions[index][1]))
            tile = rules_copy(reader.read(cache_file, position)).convert("RGB")
            unusable = background_mask(
                tile, settings.background_cutoff, settings.mask_hole_px, False
            )
            ink = (
                None
                if slide_ink is None
                else slide_ink.for_tile(position, rules_px(tile_size_px))
            )
            yield np.asarray(tile), unusable | ink_mask(np.asarray(tile), rule, ink)

    try:
        tissue, blood = collect_slide_pixels(
            tiles(), settings.rbc, settings.rbc_min_px, settings.rbc_fill_px
        )
    finally:
        reader.close()
    return SlideMacenko(
        reference, tissue, settings.rbc, blood, target, settings.rbc_min_px,
        settings.rbc_fill_px,
    )
