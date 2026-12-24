"""Which files each step reads and writes: the run's stages and their folders.

This is the only module that knows how the steps connect. The steps take input
paths and an output path, and the scheduler only sees `Step` objects.

Results are organised by experiment and run:

    <output_dir>/<experiment>/
        shared/                      work every run of the experiment reuses
            tile_positions/T/            tile positions per slide
            filtered_positions/T-F/      with filters: tile positions after them
            patient_positions/G/         all tile positions of a patient
            slide_features/E/T/          extract_then_sample: per-slide features
            patient_features/E/G/        extract_then_sample: patient features
            overviews/tiles/T/           tile thumbnails
            overviews/filters/T-F/       with filters: the removed tiles, by reason
        <run>/                       one run (a sampling method, a model, ...)
            config.yaml  README.md       what it ran with, and a guide to the folder
            sampled_positions/           sample_then_extract: the sampled tiles
            sampled_features/            extract_then_sample: the sampled tiles
            features/                    training bags (sampled tiles with features)
            embeddings/<encoder>/        one embedding per patient (with an encoder)
                chunk<n>-seed<k>/            with encoding.chunk_size (below it)
                slides_<mean|max|concat<k>>/ with slide_aggregation (below that)
            slide_embeddings/<encoder>/  per-slide encoding: one per slide
            overviews/                   sampling thumbnails (save_sampling_visualisations)
            logs/                        worker logs

T = tiling settings (e.g. `256um_224px_3fa91c`), G = `T_gap1`, E = the extractor.
The shared folders are keyed by the settings that shape them, so runs of one
experiment can differ in tile size or extractor and still share what they can.
README.md in each run (see `describe.py`) draws the steps and lists the folders.

Unless keep_intermediates is false (the default is true), earlier stages' files are
kept, which is what lets runs reuse them. Without it, a stage's files are deleted
once the next stage has written its own, so another run can't reuse them.
"""

import dataclasses
import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from stamp.distributed.fs import ensure_dir
from stamp.distributed.workqueue import Step
from stamp.encoding.encoder import Encoder
from stamp.preprocessing.config import PreprocessingConfig
from stamp.preprocessing.data.clinical import Patient, Slide
from stamp.preprocessing.extractor import Extractor
from stamp.preprocessing.pipeline import describe
from stamp.preprocessing.pipeline.config import (
    ENCODING_STEPS,
    PipelineConfig,
    StepName,
)
from stamp.preprocessing.slides.rules_size import RULES_PX
from stamp.preprocessing.steps import (
    aggregate,
    combine,
    encode,
    extract,
    filtering,
    import_slides,
    sample,
    tile,
)
from stamp.preprocessing.steps.models import (
    Lazy,
    encoder_accepts,
    load_encoder,
    load_extractor,
)

SLIDE_STEPS = frozenset(
    {StepName.TILE, StepName.FILTER, StepName.IMPORT_SLIDES, StepName.EXTRACT_SLIDES}
)
"""Steps that write one file per slide; the others write one file per patient."""

CONFIG_FILE = "config.yaml"
"""Written into the run folder: the configuration it ran with."""


@dataclass(frozen=True)
class Stage:
    step: StepName
    folder: Path
    per_slide: bool
    kept: bool
    """Never deleted by later stages (training features, embeddings)."""

    shared: bool = False
    """Lives in the experiment's shared folder (used by all its runs)."""

    def file_of(self, item: Slide | Patient) -> Path:
        return self.folder / f"{item.file_stem}.h5"


@dataclass(frozen=True)
class Layout:
    experiment_dir: Path
    run_dir: Path
    stages: tuple[Stage, ...]
    tile_overviews: Path
    filter_overviews: Path
    sampling_overviews: Path

    @property
    def shared_dir(self) -> Path:
        return self.experiment_dir / "shared"

    @property
    def logs(self) -> Path:
        return self.run_dir / "logs"

    def stage(self, step: StepName) -> Stage:
        return next(stage for stage in self.stages if stage.step == step)

    @property
    def training_bags(self) -> Path:
        """The run's `features` folder: the last stage before encoding."""
        return [s for s in self.stages if s.step not in ENCODING_STEPS][-1].folder

    @property
    def embeddings(self) -> Path | None:
        """The final embeddings: the last encoding stage's folder."""
        encoding = [s for s in self.stages if s.step in ENCODING_STEPS]
        return encoding[-1].folder if encoding else None


def run_name(pre: PreprocessingConfig, cfg: PipelineConfig) -> str:
    """The run's folder name: `pipeline.run`, or derived from the extractor and
    the sampling settings."""
    if cfg.run:
        return cfg.run
    stain = f"-{cfg.stain.method}" if cfg.stain.enabled else ""
    if cfg.stain.enabled and cfg.stain.scope == "slide":
        stain += f"-slide-{cfg.stain.rbc}"
    return f"{pre.extractor}-{cfg.sampling.tag}{stain}"


def encoding_possible(pre: PreprocessingConfig, cfg: PipelineConfig) -> bool:
    """Whether the encoder accepts the features the extractor makes."""
    return cfg.encoder is None or encoder_accepts(cfg.encoder, pre.extractor)


def active_steps(pre: PreprocessingConfig, cfg: PipelineConfig) -> list[StepName]:
    """`cfg.default_steps()`, without encoding if the encoder can't use the
    extractor's features (e.g. TITAN needs conch1_5)."""
    steps = cfg.default_steps()
    if encoding_possible(pre, cfg):
        return steps
    return [s for s in steps if s not in ENCODING_STEPS]


def layout_for(pre: PreprocessingConfig, cfg: PipelineConfig) -> Layout:
    steps = active_steps(pre, cfg)
    last_data_step = [s for s in steps if s not in ENCODING_STEPS][-1]
    extractor = str(pre.extractor)
    base = _base_tag(pre, cfg)
    # What the filter step leaves: names everything after it (and only that, so
    # the tile positions and overviews stay shared with unfiltered runs).
    derived = f"{base}-{cfg.filters.tag}" if cfg.filters.tag else base
    patient = f"{derived}_gap{cfg.virtual_gap_tiles}"

    experiment_dir = pre.output_dir / cfg.experiment
    run_dir = experiment_dir / run_name(pre, cfg)
    shared_dir = experiment_dir / "shared"

    stages = []
    has_feats = False
    for step in steps:
        has_feats |= step in (
            StepName.IMPORT_SLIDES,
            StepName.EXTRACT_SLIDES,
            StepName.EXTRACT,
        )
        shared = False
        if step in ENCODING_STEPS:
            folder = _embedding_folder(step, cfg, run_dir)
        elif step == last_data_step:
            folder = run_dir / "features"
        elif step == StepName.SAMPLE:
            folder = run_dir / (
                "sampled_features" if has_feats else "sampled_positions"
            )
        else:
            folder = shared_dir / _shared_folder(
                step, has_feats, extractor, base, derived, patient
            )
            shared = True
        stages.append(
            Stage(
                step=step,
                folder=folder,
                per_slide=step in SLIDE_STEPS,
                kept=step == last_data_step or step in ENCODING_STEPS,
                shared=shared,
            )
        )
    return Layout(
        experiment_dir=experiment_dir,
        run_dir=run_dir,
        stages=tuple(stages),
        tile_overviews=shared_dir / "overviews" / "tiles" / base,
        filter_overviews=shared_dir / "overviews" / "filters" / derived,
        sampling_overviews=run_dir / "overviews",
    )


def _embedding_folder(step: StepName, cfg: PipelineConfig, run_dir: Path) -> Path:
    """Where an encoding step writes, inside the run: `embeddings/<encoder>` (or
    `slide_embeddings/<encoder>` for per-slide encoding), then `chunk<n>-seed<k>`
    with chunking, and for the aggregate step `slides_<aggregation>`."""
    per_slide = cfg.encoding.slide_aggregation is not None
    top = "slide_embeddings" if per_slide and step == StepName.ENCODE else "embeddings"
    folder = run_dir / top / str(cfg.encoder)
    if cfg.encoding.tag is not None:
        folder /= cfg.encoding.tag
    if step == StepName.AGGREGATE:
        folder /= str(cfg.encoding.aggregation_tag)
    return folder


def _shared_folder(
    step: StepName,
    has_feats: bool,
    extractor: str,
    base: str,
    derived: str,
    patient: str,
) -> Path:
    match step:
        case StepName.TILE:
            return Path("tile_positions", base)
        case StepName.FILTER:
            return Path("filtered_positions", derived)
        case StepName.IMPORT_SLIDES | StepName.EXTRACT_SLIDES:
            return Path("slide_features", extractor, derived)
        case StepName.COMBINE if has_feats:
            return Path("patient_features", extractor, patient)
        case StepName.COMBINE:
            return Path("patient_positions", patient)
    raise ValueError(f"no shared folder for step {step}")


def _base_tag(pre: PreprocessingConfig, cfg: PipelineConfig) -> str:
    """Names the per-slide tiles: the tiling settings, or the imported features."""
    if cfg.slide_feat_dir is not None:
        digest = _digest(str(cfg.slide_feat_dir.resolve()), cfg.drop_edge_tiles)
        return f"imported_{digest}"
    # With the tiling version, so positions found by an older tiler aren't reused.
    digest = _digest(
        pre.brightness_cutoff,
        pre.canny_cutoff,
        cfg.drop_edge_tiles,
        pre.tiling_version,
        # before `rules_size`, larger tiles were judged at their own size
        *((RULES_PX,) if pre.tile_size_px > RULES_PX else ()),
    )
    return f"{pre.tile_size_um:g}um_{pre.tile_size_px}px_{digest}"


def _digest(*parts: object) -> str:
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:6]


@dataclass(frozen=True)
class ModelLoaders:
    """How to get the models. Tests swap in small fakes here."""

    extractor: Lazy[Extractor]
    encoder: Lazy[Encoder]

    @classmethod
    def from_config(
        cls, pre: PreprocessingConfig, cfg: PipelineConfig
    ) -> "ModelLoaders":
        def missing_encoder() -> Encoder:
            raise ValueError("pipeline.encoder is not set")

        encoder_device = cfg.encoder_device or str(pre.device)
        return cls(
            extractor=Lazy(partial(load_extractor, pre.extractor, str(pre.device))),
            encoder=Lazy(
                partial(load_encoder, cfg.encoder, encoder_device)
                if cfg.encoder is not None
                else missing_encoder
            ),
        )


def build_plan(
    pre: PreprocessingConfig,
    cfg: PipelineConfig,
    patients: list[Patient],
    models: ModelLoaders,
) -> dict[StepName, Step]:
    """A `Step` for every stage of this configuration, wired to its folders."""
    layout = layout_for(pre, cfg)
    runners = _runners(pre, cfg, layout, models)
    slides = [s for p in patients for s in p.slides if s.path is not None]
    patient_of = {s.slide_id: p for p in patients for s in p.slides}

    def item_in(stage: Stage, item: Slide | Patient) -> Slide | Patient | None:
        """`item` as `stage` sees it: a slide stage has no single file per patient."""
        if stage.per_slide:
            return item if isinstance(item, Slide) else None
        return patient_of[item.slide_id] if isinstance(item, Slide) else item

    plan: dict[StepName, Step] = {}
    for index, stage in enumerate(layout.stages):
        previous = layout.stages[index - 1] if index > 0 else None
        # Later stages whose files show this item was consumed. Encoding never
        # deletes its input, so its output doesn't count.
        later = [s for s in layout.stages[index + 1 :] if s.step not in ENCODING_STEPS]

        def inputs_of(
            item: Slide | Patient,
            stage: Stage = stage,
            previous: Stage | None = previous,
        ) -> list[Path]:
            if stage.step == StepName.IMPORT_SLIDES and isinstance(item, Slide):
                return [
                    import_slides.stamp_feature_file(item, _import_settings(pre, cfg))
                ]
            if previous is None:
                return []
            if previous.per_slide and isinstance(item, Patient):
                return [previous.file_of(s) for s in item.slides]
            return [previous.file_of(item)]

        def later_outputs_of(
            item: Slide | Patient, later: list[Stage] = later
        ) -> list[Path]:
            return [s.file_of(i) for s in later if (i := item_in(s, item)) is not None]

        plan[stage.step] = Step(
            name=str(stage.step),
            items=slides if stage.per_slide else patients,
            output_of=stage.file_of,
            inputs_of=inputs_of,
            run=runners[stage.step],
            allow_missing_inputs=(
                stage.step == StepName.COMBINE and cfg.allow_missing_slides
            ),
            later_outputs_of=later_outputs_of,
            delete_inputs_when_done=(
                not cfg.keep_intermediates
                and previous is not None
                and not previous.kept
                and stage.step != StepName.IMPORT_SLIDES  # inputs are the user's files
            ),
        )
    return plan


def _base_extraction(
    pre: PreprocessingConfig, cfg: PipelineConfig
) -> extract.ExtractionSettings:
    return extract.ExtractionSettings(
        device=str(pre.device),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        precision=cfg.precision,
    )


def extraction_settings(
    pre: PreprocessingConfig, cfg: PipelineConfig
) -> extract.ExtractionSettings:
    """What the `extract` step does to the tiles: masks and stain normalisation."""
    return dataclasses.replace(
        _base_extraction(pre, cfg),
        stain_method=cfg.stain.method,
        stain_reference=cfg.stain.reference,
        stain_scope=cfg.stain.scope,
        stain_slide_tiles=cfg.stain.slide_tiles,
        rbc=cfg.stain.rbc,
        rbc_min_px=cfg.stain.rbc_min_px,
        rbc_fill_px=cfg.stain.rbc_fill_px,
        rbc_reference=cfg.stain.rbc_reference or cfg.stain.reference,
        mask_background=cfg.filters.mask_background,
        background_cutoff=cfg.filters.background_cutoff,
        mask_hole_px=cfg.filters.mask_hole_px,
        stain_tissue_only=cfg.filters.stain_tissue_only,
        mask_outer_only=cfg.filters.mask_outer_only,
        pen_mask=cfg.filters.pen_mask,
        max_white=cfg.filters.max_white,
    )


def _runners(
    pre: PreprocessingConfig, cfg: PipelineConfig, layout: Layout, models: ModelLoaders
) -> dict[StepName, Callable[..., None]]:
    """The function that does each step's work, with its settings bound."""
    runners: dict[StepName, Callable[..., None]] = {
        StepName.TILE: partial(
            tile.run,
            settings=tile.TilingSettings.from_config(
                pre,
                cache_dir=pre.cache_dir or pre.output_dir / "tile_cache",
                drop_edge_tiles=cfg.drop_edge_tiles,
                overview_dir=layout.tile_overviews,
            ),
        ),
        StepName.FILTER: partial(
            filtering.run,
            settings=filtering.FilterSettings(
                filters=cfg.filters,
                overview_dir=layout.filter_overviews
                if pre.save_visualisations
                else None,
                overview_max_dimension=pre.visualisation_max_dimension,
            ),
        ),
        StepName.EXTRACT_SLIDES: partial(
            extract.run, extractor=models.extractor, settings=_base_extraction(pre, cfg)
        ),
        StepName.COMBINE: partial(
            combine.run,
            settings=combine.CombineSettings(gap_tiles=cfg.virtual_gap_tiles),
        ),
        StepName.SAMPLE: partial(
            sample.run,
            settings=cfg.sampling,
            overview_dir=layout.sampling_overviews
            if pre.save_sampling_visualisations
            else None,
            overview_max_dimension=pre.visualisation_max_dimension,
        ),
        StepName.EXTRACT: partial(
            extract.run,
            extractor=models.extractor,
            settings=extraction_settings(pre, cfg),
        ),
        StepName.AGGREGATE: partial(
            aggregate.run,
            settings=aggregate.AggregationSettings(
                method=cfg.encoding.slide_aggregation or "mean",
                max_slides=cfg.encoding.max_slides,
            ),
        ),
        StepName.ENCODE: partial(
            encode.run,
            encoder=models.encoder,
            settings=encode.EncodingSettings(
                device=cfg.encoder_device or str(pre.device),
                chunk_size=cfg.encoding.chunk_size,
                seed=cfg.encoding.seed,
                per_slide=cfg.encoding.slide_aggregation is not None,
            ),
        ),
    }
    if cfg.slide_feat_dir is not None:
        runners[StepName.IMPORT_SLIDES] = partial(
            import_slides.run, settings=_import_settings(pre, cfg)
        )
    return runners


def _import_settings(
    pre: PreprocessingConfig, cfg: PipelineConfig
) -> import_slides.ImportSettings:
    if cfg.slide_feat_dir is None:
        raise ValueError("import_slides needs pipeline.slide_feat_dir")
    return import_slides.ImportSettings(
        feat_dir=cfg.slide_feat_dir,
        wsi_dir=pre.wsi_dir,
        default_slide_mpp=pre.default_slide_mpp,
        drop_edge_tiles=cfg.drop_edge_tiles,
    )


def run_config(pre: PreprocessingConfig, cfg: PipelineConfig) -> dict[str, Any]:
    """The configuration a run used, as written to `config.yaml`. Leaves out what
    doesn't change the results (hosts, locking, which steps were asked for)."""
    return {
        "preprocessing": pre.model_dump(mode="json"),
        "pipeline": cfg.model_dump(
            mode="json", exclude={"workers", "coordination", "steps"}
        ),
    }


def prepare_run(pre: PreprocessingConfig, cfg: PipelineConfig) -> Layout:
    """Create the run's folder with its `config.yaml`, `README.md`, and the
    experiment's index, before any step runs.

    A run folder is for one set of results. If it already holds a config with
    different result-shaping settings (another seed, tile size, extractor, ...),
    stop: the new results would be mixed up with, or mistaken for, the old ones.
    """
    layout = layout_for(pre, cfg)
    config = run_config(pre, cfg)
    path = layout.run_dir / CONFIG_FILE
    if path.exists():
        _check_same_run(layout.run_dir, yaml.safe_load(path.read_text()), config)

    ensure_dir(layout.run_dir)
    _write_if_changed(
        path,
        "# The configuration this run was made with.\n"
        + yaml.safe_dump(config, sort_keys=False),
    )
    _write_if_changed(
        layout.run_dir / "README.md", describe.describe_run(pre, cfg, layout)
    )
    _write_if_changed(
        layout.experiment_dir / "README.md",
        describe.describe_experiment(layout.experiment_dir),
    )
    return layout


def _write_if_changed(path: Path, text: str) -> None:
    if path.exists() and path.read_text() == text:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _identity(config: dict[str, Any]) -> dict[str, Any]:
    """The settings of a config that shape a run's results (not, e.g., the
    encoder: embeddings of several encoders can sit in one run)."""
    pre, pipeline = config["preprocessing"], config["pipeline"]
    return {
        "sampling": _sampling_identity(pipeline["sampling"]),
        "stain": _stain_identity(pipeline.get("stain"), pipeline.get("filters")),
        "filters": _filters_identity(pipeline.get("filters")),
        "order": pipeline["order"],
        "drop_edge_tiles": pipeline["drop_edge_tiles"],
        "virtual_gap_tiles": pipeline["virtual_gap_tiles"],
        "slide_feat_dir": pipeline["slide_feat_dir"],
        # only when it isn't the default, so runs recorded before it existed still match
        **({"precision": "half"} if pipeline.get("precision") == "half" else {}),
        # larger tiles used to be judged at their own size
        **({"rules_px": RULES_PX} if pre["tile_size_px"] > RULES_PX else {}),
        # imported features don't come from this pipeline's tiler
        "tiling_version": None
        if pipeline["slide_feat_dir"]
        else pre.get("tiling_version", 1),
        **{
            key: pre[key]
            for key in (
                "extractor",
                "tile_size_um",
                "tile_size_px",
                "brightness_cutoff",
                "canny_cutoff",
            )
        },
    }


def _sampling_identity(sampling: dict[str, Any]) -> dict[str, Any]:
    """The sampling settings, without those at their default that older configs
    did not record."""
    if sampling.get("spare_tiles", 0) == 0:
        return {k: v for k, v in sampling.items() if k != "spare_tiles"}
    return sampling


def _filters_identity(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """The filter settings that shape results; None when no filter is on (also for
    configs recorded before filters existed). Settings at their default are left
    out, so the identity is the same as before they existed."""
    if not filters or (
        filters["pen"] is None
        and filters["min_tissue"] is None
        and filters.get("min_he_fraction") is None
        and not filters.get("mask_background", False)
        and not filters.get("stain_tissue_only", False)
        and filters.get("pen_mask") is None
        and filters.get("tile_quality") is None
        and filters.get("max_white") is None
        and filters.get("min_tissue_after_masking") is None
    ):
        return None
    identity = dict(filters)
    if isinstance(identity.get("pen_mask"), dict):
        identity["pen_mask"] = {
            k: v
            for k, v in identity["pen_mask"].items()
            if v or k not in ("blue_teal", "black_lines")
        }
    # Masks are always white since tiling version 2, which tells older runs apart.
    identity.pop("mask_fill", None)
    for key, default in (
        ("pen_dilation", 0),
        ("pen_grow", None),
        ("mask_background", False),
        ("stain_tissue_only", False),
        ("mask_outer_only", False),
        ("pen_mask", None),
        ("pen_after_stain", []),
        ("min_he_fraction", None),
        ("tile_quality", None),
        ("max_white", None),
        ("min_tissue_after_masking", None),
    ):
        if identity.get(key, default) == default:
            identity.pop(key, None)
    if not identity.keys() & {
        "mask_background",
        "stain_tissue_only",
        "min_tissue_after_masking",
    }:
        identity.pop("mask_hole_px", None)
    return identity


def _stain_identity(
    stain: dict[str, Any] | None, filters: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The stain settings that shape results; None when normalisation is off (also
    for configs recorded before it existed)."""
    if not stain or stain["method"] == "none":
        return None
    identity = {"method": stain["method"], "reference": stain["reference"]}
    if stain.get("scope", "tile") == "slide":
        for key in ("scope", "slide_tiles", "rbc", "rbc_reference"):
            identity[key] = stain.get(key)
        # only when set, so runs recorded before it existed still match
        for key in ("rbc_min_px", "rbc_fill_px"):
            if stain.get(key):
                identity[key] = stain[key]
        # which pixels count as glass decides what the slide's stain is fitted on
        for key, default in (("background_cutoff", 220), ("mask_hole_px", 200)):
            identity[key] = (filters or {}).get(key, default)
    return identity


def _check_same_run(
    run_dir: Path, recorded: dict[str, Any], current: dict[str, Any]
) -> None:
    old, new = _identity(recorded), _identity(current)
    changes = []
    for key in old:
        if old[key] == new[key]:
            continue
        if isinstance(old[key], dict) and isinstance(new[key], dict):
            changes += [
                f"{key}.{k}: {old[key].get(k)!r} -> {new[key].get(k)!r}"
                for k in sorted(set(old[key]) | set(new[key]))
                if old[key].get(k) != new[key].get(k)
            ]
        else:
            changes.append(f"{key}: {old[key]!r} -> {new[key]!r}")
    if changes:
        raise ValueError(
            f"{run_dir} already holds results made with different settings "
            f"({'; '.join(changes)}). Give this run another name (pipeline.run) "
            "or experiment."
        )
