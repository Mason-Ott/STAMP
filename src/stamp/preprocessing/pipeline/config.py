"""Configuration for the patient-level preprocessing pipeline (`pipeline:` section).

Tiling and extractor settings stay in STAMP's own PreprocessingConfig
(`preprocessing:` section); this adds what the patient-level stages need.
"""

import hashlib
import re
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stamp.distributed.config import CoordinationConfig, WorkersConfig
from stamp.encoding.config import EncoderName
from stamp.preprocessing.slides.filters import PenGrowRule, PenRule
from stamp.preprocessing.slides.pen_mask import PenMaskRule
from stamp.preprocessing.slides.tile_quality import TileQualityRule
from stamp.preprocessing.stain import StainMethod, find_reference


class Order(StrEnum):
    SAMPLE_THEN_EXTRACT = "sample_then_extract"
    """tile -> combine -> sample -> extract. Only sampled tiles go through the model."""

    EXTRACT_THEN_SAMPLE = "extract_then_sample"
    """tile -> extract_slides -> combine -> sample. Every tile goes through the
    model."""


class StepName(StrEnum):
    TILE = "tile"
    """WSI -> per-slide tile positions (+ STAMP tile cache)"""

    FILTER = "filter"
    """per-slide tile positions -> per-slide tile positions without pen marks and
    mostly-empty tiles (only with `filters`)"""

    IMPORT_SLIDES = "import_slides"
    """per-slide features from plain `stamp preprocess` -> per-slide bags"""

    EXTRACT_SLIDES = "extract_slides"
    """per-slide tile positions -> per-slide features"""

    COMBINE = "combine"
    """per-slide bags -> one bag per patient"""

    SAMPLE = "sample"
    """patient bag -> patient bag with at most n_tiles tiles"""

    EXTRACT = "extract"
    """patient tile positions -> patient features"""

    ENCODE = "encode"
    """patient features -> one embedding per patient (e.g. TITAN); with
    encoding.slide_aggregation, one embedding per slide"""

    AGGREGATE = "aggregate"
    """a patient's slide embeddings -> one embedding (mean, max or concatenation)"""


ENCODING_STEPS = (StepName.ENCODE, StepName.AGGREGATE)
"""Steps after the training bags; their outputs are embeddings."""

SlideAggregation = Literal["mean", "max", "concat"]


SamplingStrategy = Literal[
    "first_n",
    "random",
    "tissue",
    "spatial",
    "entropy",
    "texture",
    "yottixel",
    "conch_kmeans",
]

STRATEGY_INPUT: dict[SamplingStrategy, Literal["positions", "images", "features"]] = {
    "first_n": "positions",
    "random": "positions",
    "spatial": "positions",
    "tissue": "images",
    "entropy": "images",
    "texture": "images",
    "yottixel": "images",
    "conch_kmeans": "features",
}
"""What each strategy looks at, which decides where it can run (see
`check_sampling`): positions work anywhere; images need the tile cache (so not
with imported features); features exist only in extract_then_sample."""
PadMode = Literal["none", "zero", "repeat"]


def _drop_retired(settings: Any, name: str, unused: object) -> Any:
    """`settings` without the removed setting `name`, so configs recorded while it
    existed still load, as long as they did not use it."""
    if not isinstance(settings, dict) or name not in settings:
        return settings
    if settings[name] and settings[name] != unused:
        raise ValueError(f"{name} was removed; delete it from the config")
    return {k: v for k, v in settings.items() if k != name}


class SamplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True

    strategy: SamplingStrategy = "first_n"
    """first_n: first tiles of each slide in raster order (top-to-bottom, then
    left-to-right).
    random: uniformly random tiles within each slide (uses `seed`).
    tissue: the tiles with the least background within each slide (see
    `background_cutoff`); ties are broken randomly (uses `seed`). Reads the
    tile images from the tile cache, so it needs the tile step.
    spatial: divide the tissue into a grid (`spatial_cell_tiles`) and sample from
    each cell in proportion to its tile count (uses `seed`).
    entropy: the tiles with the highest grey-level (Shannon) entropy.
    texture: k-means on GLCM texture statistics, keeping the tile nearest each
    cluster centre (uses `seed`).
    yottixel: RGB-histogram k-means (`color_clusters`), then spatial k-means
    within each colour cluster (uses `seed`).
    conch_kmeans: k-means on the tile features, keeping the tile nearest each
    centre (uses `seed`). Needs conch1_5 features, so only extract_then_sample.
    The quota is the number of clusters for texture and conch_kmeans."""

    n_tiles: int = Field(default=8192, gt=0)
    """Bag size per patient. Each slide gets n_tiles // n_slides tiles."""

    redistribute: bool = True
    """If a slide has fewer tiles than its quota, give the unused quota to the
    patient's other slides. If False, such patients just get a smaller bag."""

    pad_mode: PadMode = "none"
    """What to do when a patient has fewer than n_tiles tiles in total.
    none: keep the smaller bag. zero: append all-zero tiles (mask=False).
    repeat: cycle through the patient's tiles again (mask=True)."""

    seed: int = 0
    """Recorded in the run's config.yaml; a run folder that already holds results
    made with another seed is rejected (give the run another name)."""

    background_cutoff: int = Field(default=220, gt=0, lt=256)
    """tissue only: a pixel counts as background if its grey value (0-255) is at
    least this. A tile's score is its fraction of non-background pixels."""

    spatial_cell_tiles: int = Field(default=8, gt=0)
    """spatial only: side of a grid cell, in tiles."""

    color_clusters: int = Field(default=9, gt=0)
    """yottixel only: number of RGB-histogram clusters (Yottixel uses 9)."""

    @model_validator(mode="before")
    @classmethod
    def _retired(cls, settings: Any) -> Any:
        return _drop_retired(settings, "spare_tiles", 0)

    @property
    def tag(self) -> str:
        """Folder name for bags produced with these settings, e.g. first_n-8192."""
        if not self.enabled:
            return "full"
        parts = [self.strategy, str(self.n_tiles)]
        if self.strategy == "spatial":
            parts.append(f"cell{self.spatial_cell_tiles}")
        if self.strategy == "yottixel" and self.color_clusters != 9:
            parts.append(f"colors{self.color_clusters}")
        if self.strategy == "tissue" and self.background_cutoff != 220:
            parts.append(f"bg{self.background_cutoff}")
        if not self.redistribute:
            parts.append("noredist")
        if self.pad_mode != "none":
            parts.append(f"pad_{self.pad_mode}")
        return "-".join(parts)


class FiltersConfig(BaseModel):
    """Tile filters run on the tile cache after tiling (the `filter` step).

    Everything is off by default. STAMP's own background rejection
    (`preprocessing.brightness_cutoff` and `canny_cutoff`) happens earlier, in the
    tiler, and is set there. The filters here only ever remove tiles, so any
    stain normalisation later sees only what they keep.
    """

    model_config = ConfigDict(extra="forbid")

    pen: PenRule | None = None
    """Remove tiles with pen ink (black, blue, green, red). `pen: {}` uses the
    default rule; give levels to change it (see `PenRule`)."""

    pen_dilation: int = Field(default=0, ge=0)
    """Also remove every tile within this many tiles of a tile with pen ink (a square
    ring around it, diagonals included), as ink often runs past the tiles flagged and
    leaves a faint halo. 0: only the flagged tiles. Needs `pen`."""

    pen_grow: PenGrowRule | None = None
    """Follow blue, green and red strokes into their pale parts and bleeding edges: tiles next to a
    flagged tile that pass the looser tests of `PenGrowRule` are removed too, and
    so on along the stroke. Unlike `pen_dilation` this takes only tiles that show
    the same ink, not every neighbour. Black is not grown. `pen_grow: {}` uses the
    defaults. Needs `pen`."""

    min_tissue: float | None = Field(default=None, gt=0.0, le=1.0)
    """Remove tiles with less than this share of tissue pixels (grey value below
    `background_cutoff`)."""

    min_he_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    """Remove tiles in which less than this share of the pixels is H&E-coloured
    (pink, red or purple hue with some saturation, see `he_pixels`). Catches the
    tiles `min_tissue` keeps: black-and-white, blue/green-only and ink-only tiles
    have almost no such pixels (about 0-0.02), tumour and stroma tiles mostly more
    than 0.5. 0.1 removes about 4% of ordinary bag tiles."""

    tile_quality: TileQualityRule | None = None
    """Remove artefact tiles: black ink, smears, flat fluid, dark or red washes, black fibres and heavy
    blue/teal ink (see `TileQualityRule`). `tile_quality: {}` uses the defaults. Measured on the raw tile, so
    it can be combined with `min_he_fraction` (which then also removes mostly-empty tiles)."""

    min_tissue_after_masking: float | None = Field(default=None, gt=0.0, le=1.0)
    """Remove tiles with less than this share of tissue left once the ink of `pen_mask` is masked: the pixels
    that are neither ink nor glass (glass as for `mask_background`, so small pale patches inside tissue count as
    tissue; blood does too). Done in the filter step, so sampling only picks from tiles with enough tissue."""

    max_white: float | None = Field(default=None, gt=0.0, le=1.0)
    """Drop tiles whose image, as the model sees it (after the masks and stain normalisation), is at least this
    share near-white (all channels above 235), e.g. a slide-level pen mask that blanked the tile. Dropped tiles
    stay in the bag as padding rows (mask false, zero features). Needs order: sample_then_extract."""

    background_cutoff: int = Field(default=220, gt=0, lt=256)
    """A pixel is tissue if its grey value (0-255) is below this."""

    mask_background: bool = False
    """Instead of (or as well as) removing tiles with little tissue, set the
    background pixels of every tile to white just before feature extraction.
    Stain normalisation then leaves those pixels out of its estimate. Background
    pixels are those with a grey value of at least `background_cutoff`, apart from
    small patches inside tissue (see `mask_hole_px`). To keep only tiles with
    enough tissue as well, set `min_tissue`. Needs order: sample_then_extract."""

    mask_hole_px: int = Field(default=200, ge=0)
    """mask_background only: background patches smaller than this many pixels (of
    the `tile_size_px` tile) are left as tissue, e.g. pale lumen inside a gland."""

    mask_outer_only: bool = False
    """mask_background only: mask just the background that touches the tile border
    (glass around and between tissue), not background enclosed by tissue such as
    gland lumens or pale areas inside a tumour. Only changes the extract step."""

    stain_tissue_only: bool = False
    """Estimate the stain on tissue pixels only (background found as for
    `mask_background`) but leave every pixel as it is: nothing is
    masked. Isolates the effect of the stain estimate from that of the
    masks. Ignored if `mask_background` is on. Needs order: sample_then_extract."""

    pen_mask: PenMaskRule | None = None
    """Set the ink pixels of every sampled tile to white just before feature
    extraction, instead of removing the tiles: blue, green and red ink found on the
    whole slide (stroke ends and edges included) and black ink per tile, see
    `PenMaskRule`. Stain normalisation leaves them out of its estimate, like the
    background. `pen_mask: {}` uses the defaults. Independent of `pen`, which
    removes tiles in the filter step (leave `pen` off to mask only). Needs order:
    sample_then_extract."""

    @model_validator(mode="before")
    @classmethod
    def _retired(cls, settings: Any) -> Any:
        settings = _drop_retired(settings, "mask_fill", "white")  # always white now
        return _drop_retired(settings, "pen_after_stain", [])

    @model_validator(mode="after")
    def _check(self) -> "FiltersConfig":
        if self.pen_dilation and self.pen is None:
            raise ValueError("filters.pen_dilation needs filters.pen")
        if self.pen_grow is not None and self.pen is None:
            raise ValueError("filters.pen_grow needs filters.pen")
        return self

    @property
    def at_extraction(self) -> bool:
        """Whether the extract step has filtering work of its own."""
        return (
            self.mask_background
            or self.stain_tissue_only
            or self.pen_mask is not None
            or self.max_white is not None
        )

    @property
    def enabled(self) -> bool:
        return (
            self.pen is not None
            or self.min_tissue is not None
            or self.min_he_fraction is not None
            or self.min_tissue_after_masking is not None
            or self.tile_quality is not None
        )

    @property
    def tag(self) -> str | None:
        """Short digest of the settings that shape the result, None if no filter
        is on. Names the folders of everything after the filter step."""
        if not self.enabled:
            return None
        # Left out at 0 so the tags (and shared folders) of runs made before the
        # setting existed stay the same.
        # only act in the extract step
        exclude = {"mask_background", "mask_hole_px", "pen_mask", "stain_tissue_only", "mask_outer_only", "max_white"}
        if self.min_tissue_after_masking is None:
            exclude.add("min_tissue_after_masking")
        else:  # then the masks decide which tiles stay
            exclude -= {"pen_mask", "mask_hole_px", "mask_outer_only"}
        if self.tile_quality is None:
            exclude.add("tile_quality")
        if self.pen_dilation == 0:
            exclude.add("pen_dilation")
        if self.pen_grow is None:
            exclude.add("pen_grow")
        if self.min_he_fraction is None:
            exclude.add("min_he_fraction")
        settings = self.model_dump_json(exclude_defaults=False, exclude=exclude)
        return "f" + hashlib.sha1(settings.encode()).hexdigest()[:6]


class StainConfig(BaseModel):
    """Stain normalisation of the tiles that go into the feature extractor.

    Applied after every filter, just before extraction, and only to the tiles that
    are extracted. The tile cache stays raw. Only for order: sample_then_extract.
    A tile that can't be normalised (too little stain to estimate from) is used
    as it is; the count is logged and kept in the bag (`stain_failed`).
    """

    model_config = ConfigDict(extra="forbid")

    method: StainMethod = "none"

    reference: Path | None = None
    """Image (e.g. a PNG of one good tile) whose colours the tiles are matched to."""

    scope: Literal["tile", "slide"] = "tile"
    """tile: the stain of every tile is estimated from that tile alone (a tile that
    is mostly blood or one colour then gets its colours stretched onto the
    reference's, e.g. blood turns purple). slide: the stain vectors and
    concentration scaling are estimated once per slide, from `slide_tiles` random
    tiles (tissue pixels only: no glass, ink, or non-H&E colours), and applied to
    every tile of that slide. Macenko only."""

    slide_tiles: int = Field(default=250, gt=0)
    """scope slide: how many random tiles of each slide the stain is estimated from."""

    rbc: Literal["include", "exclude_fit", "raw", "normalise"] = "include"
    """scope slide: what happens to red blood cell pixels (saturated red, see
    `rbc_pixels`). include: nothing special. exclude_fit: left out of the slide's
    stain estimate, still recoloured with the rest. raw: left out of the estimate
    and left exactly as they are. normalise: left out of the estimate and
    recoloured separately, by matching the per-channel optical density mean and
    standard deviation of the slide's red blood cell pixels to those of
    `rbc_reference` (raw if the slide has too few)."""

    rbc_min_px: int = Field(default=0, ge=0)
    """rbc other than include: red spots of fewer touching pixels than this (in the
    tile as the model gets it) are treated as tissue, since pink tissue and the edges
    of nuclei can be red enough too. 0: off. A red blood cell of 7 um is about 30 pixels
    in a 224 px tile of 256 um."""

    rbc_fill_px: int = Field(default=0, ge=0)
    """rbc other than include: gaps narrower than this many pixels between red spots
    (in the tile as the rules see it, at most 224 px) count as red blood cells too, so
    a vessel packed with cells becomes one area instead of many specks. Applied after
    `rbc_min_px`. 0: off. A red blood cell is about 6 px across in a 224 px tile of
    256 um; 3 to 5 fills the gaps between packed cells. Red tissue that is already
    taken for blood grows too."""

    rbc_reference: Path | None = None
    """rbc: normalise only: image whose red blood cell pixels are the target
    colour. Defaults to `reference`, which then needs enough of them (e.g. a mosaic
    of blood-rich tiles)."""

    @property
    def enabled(self) -> bool:
        return self.method != "none"

    @model_validator(mode="after")
    def _check(self) -> "StainConfig":
        if self.enabled and self.reference is None:
            raise ValueError("stain.reference is needed for stain normalisation")
        if self.reference is not None:
            found = find_reference(self.reference)
            if not found.is_file():
                raise ValueError(f"stain.reference {self.reference} is not a file")
            if (
                self.rbc == "normalise"
                and self.rbc_reference is None
                and found.suffix == ".json"
            ):
                raise ValueError("stain.rbc: normalise needs an rbc_reference image")
        if self.scope == "slide" and self.method != "macenko":
            raise ValueError("stain.scope: slide needs stain.method: macenko")
        if self.scope == "tile" and self.rbc != "include":
            raise ValueError("stain.rbc needs stain.scope: slide")
        if self.rbc_min_px and self.rbc == "include":
            raise ValueError("stain.rbc_min_px needs stain.rbc other than include")
        if self.rbc_fill_px and self.rbc == "include":
            raise ValueError("stain.rbc_fill_px needs stain.rbc other than include")
        if self.rbc_reference is not None:
            if self.rbc != "normalise":
                raise ValueError("stain.rbc_reference needs stain.rbc: normalise")
            if not self.rbc_reference.is_file():
                raise ValueError(f"stain.rbc_reference {self.rbc_reference} is not a file")
        return self


class EncodingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_size: int | None = Field(default=None, gt=0)
    """None: encode the patient's whole bag in one go.
    Otherwise: split a patient with more than chunk_size tiles into random chunks
    of at most that size, encode each chunk, and average the chunk embeddings.
    The result has the encoder's fixed size however many tiles the patient has,
    so every tile can be used (set sampling.enabled: false)."""

    seed: int = 0
    """Which tiles go into which chunk."""

    slide_aggregation: SlideAggregation | None = None
    """None: a patient's slides are encoded together, as one virtual slide.
    Otherwise each slide is encoded on its own (chunked within the slide if
    chunk_size is set), and the patient's slide embeddings are combined by
    mean: the average; max: element-wise maximum; concat: one after the other
    (slide order = sorted slide ids), zero-padded to `max_slides` slides.
    The per-slide embeddings are kept, so trying another aggregation only
    reruns the cheap `aggregate` step."""

    max_slides: int | None = Field(default=None, gt=0)
    """concat only: the embedding has max_slides * (encoder size) numbers.
    Must be at least the largest number of slides of any patient."""

    @model_validator(mode="after")
    def _check(self) -> "EncodingConfig":
        if (self.slide_aggregation == "concat") != (self.max_slides is not None):
            raise ValueError(
                "encoding.max_slides is needed for, and only for, "
                "slide_aggregation: concat"
            )
        return self

    @property
    def tag(self) -> str | None:
        """Folder name for embeddings made with these chunk settings, None if whole."""
        if self.chunk_size is None:
            return None
        return f"chunk{self.chunk_size}-seed{self.seed}"

    @property
    def aggregation_tag(self) -> str | None:
        if self.slide_aggregation is None:
            return None
        if self.slide_aggregation == "concat":
            return f"slides_concat{self.max_slides}"
        return f"slides_{self.slide_aggregation}"


class ClinicalColumns(BaseModel):
    """Accepted column names for each field of the clinical table, in priority order."""

    model_config = ConfigDict(extra="forbid")

    patient_id: list[str] = ["patient_id", "Patient"]
    slide_id: list[str] = ["slide_id", "StudyID/SlideID"]
    label: list[str] = ["label", "isLNM"]
    hospital: list[str] = ["hospital"]


class PipelineConfig(BaseModel):
    """Settings for `stamp preprocess` when run as the patient-level pipeline.

    Tiling and extractor settings (wsi_dir, output_dir, tile sizes, extractor,
    device, cache_dir, cutoffs, ...) come from the `preprocessing` section.
    """

    model_config = ConfigDict(extra="forbid")

    experiment: str
    """Name of the experiment (a question you answer with one or more runs). Its
    results go in `<output_dir>/<experiment>/`: a `shared/` folder for the work all
    its runs reuse (tiling, combining, slide features), and one folder per run."""

    run: str | None = None
    """Name of this run's folder inside the experiment. Default: derived from the
    extractor and sampling settings (e.g. `conch1_5-first_n-8192`). A sweep gives
    every run its own name."""

    clinical_table: Path
    """CSV with patient_id, slide_id, label, hospital (or the aliases in `columns`)."""

    columns: ClinicalColumns = ClinicalColumns()

    order: Order = Order.SAMPLE_THEN_EXTRACT

    steps: list[StepName] | None = None
    """Steps to run. Default: every step for `order` (see `default_steps`).
    Overridden on the command line by `--steps`."""

    sampling: SamplingConfig = SamplingConfig()

    filters: FiltersConfig = FiltersConfig()

    stain: StainConfig = StainConfig()

    slide_feat_dir: Path | None = None
    """extract_then_sample only: per-slide features from plain `stamp preprocess`
    (e.g. .../conch1_5-c1ab6684). Replaces the tile and extract_slides steps with
    import_slides."""

    encoder: EncoderName | None = None
    """Optional slide encoder (e.g. titan) run on each patient's bag."""

    encoding: EncodingConfig = EncodingConfig()

    encoder_device: str | None = None
    """Device for the encoder. Default: preprocessing.device."""

    batch_size: int = Field(default=64, gt=0)

    precision: Literal["full", "half"] = "full"
    """half: run the extractor in half precision (float16), about 3 times faster on a GPU.
    Features are saved as float16 either way and differ by about 0.1%, so use one setting
    for a whole experiment. Without effect on a CPU."""

    num_workers: int = Field(default=4, ge=0)
    """DataLoader workers decoding cached JPEG tiles during extraction."""

    allow_missing_slides: bool = False
    """If False, a patient with a missing or failed slide is an error.
    If True, the patient is combined from the slides that are available."""

    keep_intermediates: bool = True
    """Keep every stage's files. This is what lets other runs in the same
    output_dir reuse them (other sampling settings, encoders or extractors, or
    the other order). If False, a stage's files are deleted once the next stage
    has written its own, so only the latest finished stage remains (plus the
    training features and embeddings): saves disk, but a run with different
    settings starts again from the slides. Slide features of
    extract_then_sample are the biggest files."""

    drop_edge_tiles: bool = True
    """Drop tiles that extend past the bottom/right edge of the scan. STAMP's tiler
    can keep these (they are partly black padding)."""

    virtual_gap_tiles: int = Field(default=1, ge=0)
    """Empty tiles between slides when laying a patient's slides side by side."""

    coordination: CoordinationConfig = CoordinationConfig()

    workers: WorkersConfig | None = None
    """Hosts to run on with `stamp workers start`. Not needed to run locally."""

    @model_validator(mode="after")
    def _check_names(self) -> "PipelineConfig":
        for field, name in (("experiment", self.experiment), ("run", self.run)):
            if name is None:
                continue
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                raise ValueError(
                    f"pipeline.{field} {name!r}: use letters, digits, _ - and . only"
                )
            if name == "shared":
                raise ValueError(f"pipeline.{field} can't be 'shared' (reserved)")
        return self

    @model_validator(mode="after")
    def _check(self) -> "PipelineConfig":
        if self.slide_feat_dir is not None and self.order != Order.EXTRACT_THEN_SAMPLE:
            raise ValueError(
                "slide_feat_dir only applies to order: extract_then_sample"
            )
        check_sampling(self)
        if self.stain.enabled and self.order != Order.SAMPLE_THEN_EXTRACT:
            raise ValueError(
                "pipeline.stain only applies to order: sample_then_extract "
                f"(not {self.order})"
            )
        if self.filters.at_extraction:
            if self.order != Order.SAMPLE_THEN_EXTRACT:
                raise ValueError(
                    "pipeline.filters.mask_background, stain_tissue_only and pen_mask only "
                    f"apply to order: sample_then_extract (not {self.order})"
                )
        if self.filters.enabled and self.slide_feat_dir is not None:
            raise ValueError(
                "pipeline.filters need the tile images, but slide_feat_dir imports "
                "features without a tile cache"
            )
        if self.encoder is None and (
            self.encoding.chunk_size is not None
            or self.encoding.slide_aggregation is not None
        ):
            raise ValueError(
                "encoding.chunk_size and encoding.slide_aggregation need "
                "pipeline.encoder"
            )
        if self.steps is not None:
            check_steps(self, self.steps)
        return self

    def default_steps(self) -> list[StepName]:
        """All steps that make sense for this configuration, in run order."""
        if self.order == Order.SAMPLE_THEN_EXTRACT:
            steps = [StepName.TILE, StepName.COMBINE, StepName.SAMPLE, StepName.EXTRACT]
        elif self.slide_feat_dir is not None:
            steps = [StepName.IMPORT_SLIDES, StepName.COMBINE, StepName.SAMPLE]
        else:
            steps = [
                StepName.TILE,
                StepName.EXTRACT_SLIDES,
                StepName.COMBINE,
                StepName.SAMPLE,
            ]
        if self.filters.enabled and StepName.TILE in steps:
            steps.insert(steps.index(StepName.TILE) + 1, StepName.FILTER)
        if not self.sampling.enabled:
            steps.remove(StepName.SAMPLE)
        if self.encoder is not None:
            steps.append(StepName.ENCODE)
            if self.encoding.slide_aggregation is not None:
                steps.append(StepName.AGGREGATE)
        return steps


def check_steps(cfg: PipelineConfig, steps: Sequence[StepName]) -> None:
    """Reject steps that don't belong to the configured order, before anything runs."""
    allowed = set(cfg.default_steps())
    if cfg.encoder is None and (
        step := next((s for s in steps if s in ENCODING_STEPS), None)
    ):
        raise ValueError(f"step '{step}' needs pipeline.encoder (e.g. titan)")
    if StepName.AGGREGATE in steps and cfg.encoding.slide_aggregation is None:
        raise ValueError("step 'aggregate' needs pipeline.encoding.slide_aggregation")
    if StepName.SAMPLE in steps and not cfg.sampling.enabled:
        raise ValueError("step 'sample' needs pipeline.sampling.enabled: true")
    if bad := [str(s) for s in steps if s not in allowed]:
        raise ValueError(
            f"steps {bad} don't apply to order {cfg.order}"
            f"{' with slide_feat_dir' if cfg.slide_feat_dir else ''}; "
            f"valid steps: {[str(s) for s in cfg.default_steps()]}"
        )


def check_sampling(cfg: PipelineConfig) -> None:
    """Reject a sampling strategy that can't work where this configuration
    samples: before anything runs, with what to change."""
    if not cfg.sampling.enabled:
        return
    strategy = cfg.sampling.strategy
    needs = STRATEGY_INPUT[strategy]
    if needs == "features" and cfg.order != Order.EXTRACT_THEN_SAMPLE:
        raise ValueError(
            f"sampling strategy '{strategy}' uses the tile features, which only "
            f"exist before sampling in order: extract_then_sample (not {cfg.order})"
        )
    if needs == "images" and cfg.slide_feat_dir is not None:
        raise ValueError(
            f"sampling strategy '{strategy}' uses the tile images, but "
            "slide_feat_dir imports features without a tile cache; use a "
            "strategy that only needs positions (first_n, random, spatial)"
        )
