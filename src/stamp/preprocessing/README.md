# Preprocessing

Turns WSIs into what training needs. Two ways to run it:

* **Per-slide (STAMP's original):** `stamp preprocess` with only a
  `preprocessing:` section writes one feature file per slide.
* **Patient-level pipeline:** add a `pipeline:` section and `stamp preprocess`
  instead writes one tile bag per patient, with optional sampling and an
  optional slide encoder (e.g. TITAN). The rest of this file is about this.

```
sample_then_extract:  tile -> combine -> sample -> extract [-> encode]
extract_then_sample:  tile -> extract_slides -> combine -> sample [-> encode]
                      (with slide_feat_dir: import_slides -> combine -> sample)
```

## Config

```yaml
preprocessing:            # unchanged: tiling + extractor settings
  output_dir: /data/out
  wsi_dir: /data/wsis
  cache_dir: /data/out/tile_cache
  extractor: conch1_5
  device: cuda

pipeline:
  experiment: sampling_comparison       # the question; results go in <output_dir>/<experiment>/
  run: entropy                          # optional: this run's folder name
  clinical_table: /data/clinical.csv   # patient_id, slide_id, label, hospital
  order: sample_then_extract
  sampling: {n_tiles: 8192, strategy: first_n, pad_mode: none}
  encoder: titan                        # optional
```

`slide_id` is the WSI file name without its extension. Patients are keyed by
`hospital_patientid`, the same `group_key` the split pipeline uses. All
settings are documented in `pipeline/config.py` and `distributed/config.py`.

## Tile filters and stain normalisation

By default all filtering happens **before** stain normalisation, so the normaliser
only sees tiles that passed every filter (two options below move some of it into
the extract step). Everything is off by default.

```yaml
pipeline:
  filters:
    pen: {}                  # remove pen ink (black/blue/green/red); {} = default rule
    min_tissue: 0.5          # remove tiles with < 50% tissue pixels
    background_cutoff: 220   # grey value from which a pixel is background
  stain:
    method: macenko            # or reinhard
    reference: /data/stain_reference.png   # tiles are recoloured to match this
```

- **Where each runs.** STAMP's tiler still rejects background with
  `preprocessing.brightness_cutoff` and `canny_cutoff` (these re-tile when
  changed). `filters` is a new `filter` step between `tile` and `combine` that reads
  the tile cache and writes the surviving positions to
  `shared/filtered_positions/<T>-<F>/` (F is a digest of the filter settings; later
  shared folders carry it too, so runs with other filters don't mix). It never
  touches the tile cache, so the cache stays shared with plain `stamp preprocess`.
  Works in both orders. Not with `slide_feat_dir` (no tile images).
- **Measuring a filter.** Each tile counts for the first filter that removes it
  (pen before tissue). The counts per reason are logged and kept in each slide
  file (`SlideInfo.filtered`). With `save_visualisations`, the removed tiles are
  outlined by reason in `shared/overviews/filters/<T>-<F>/`. Tune the pen rule
  with `scripts/pen_mark_preview.py` (it uses the same rule).
- **Stain normalisation** recolours each tile just before the feature extractor
  sees it (`macenko` or `reinhard`, via `torchstain`: install the `stain` extra). The tile cache
  stays raw. Only for `order: sample_then_extract`: sampling still looks at raw
  tiles, then only the sampled tiles are normalised. A tile it can't normalise
  (too little stain) is used as it is; the count is logged and stored in the
  training bag (`stain`, `stain_failed`). The method and reference are part of the
  run's identity, so a run folder rejects another stain setting, and the default
  run name gets `-macenko`.
- **Choosing a reference.** `scripts/pick_stain_reference.py <tile_cache> --out-dir
  refs/` proposes typical tiles (after the filters, if you give `--config`); pick
  one from `refs/candidates.png`.

### Filtering at extraction time (`sample_then_extract` only)

```yaml
pipeline:
  filters:
    min_tissue: 0.25            # still remove tiles with < 25% tissue ...
    mask_background: true       # ... and set the glass pixels of the rest to white
    mask_hole_px: 200           # glass patches under 200 px (lumen, fat) stay tissue
    pen: {}
  stain: {method: macenko, reference: ...}
```

- **`mask_background`** sets the background pixels of every sampled tile to
  white just before the model. A pixel is background if its grey value is at
  least `background_cutoff`, except patches smaller than `mask_hole_px`. The mask
  comes from the raw tile. Stain normalisation then estimates its stain (Macenko)
  or colour statistics (Reinhard) from the non-masked pixels only and recolours
  only those, so masked pixels never enter the average. The reference image is fit the same way (its glass pixels are
  left out too). It is a setting of its own:
  use `min_tissue` as well to drop near-empty tiles, or without it to keep every
  tile. It does not change the filter step, so it shares `shared/` with runs
  without it. A tile whose non-masked pixels are too few (< 100) counts as a stain
  failure and goes in raw (still masked).
- **`precision: half`** (default `full`) runs the extractor in float16, about 3 times faster on
  a GPU. Features are saved as float16 either way; conch1_5's differ by about 0.1% from full
  precision. A run can't mix the two, and an experiment shouldn't either.
- **`stain.scope: slide`** (Macenko only) estimates the stain once per slide instead
  of once per tile. The stain vectors and concentration scaling come from the
  tissue pixels (no glass, ink, or non-H&E colours) of `slide_tiles` random tiles of the
  slide (default 250), and every tile of the slide is recoloured with them. This stops a
  tile that is mostly blood, or one colour, from being stretched onto the reference's two
  stains (per-tile Macenko turns red blood cells purple). The fit takes about 4 s per
  slide and is repeated for every patient that uses the slide.
- **`stain.rbc`** (slide scope): `include` (default), `exclude_fit` (red blood cells,
  saturated red pixels, are left out of the slide's stain estimate but recoloured),
  `raw` (left out and left unchanged), `normalise` (left out and recoloured by
  matching their optical-density mean/std to the red blood cells of `stain.rbc_reference`,
  default `stain.reference`; raw on a slide with < 2000 of them). Red blood cell share
  varies from 0.1% to 12% between slides, and including them rotates the eosin vector by up to ~19 degrees.
- **`stain.rbc_min_px`** (default 0 = off): red spots of fewer touching pixels than this are
  treated as tissue, because eosin-rich tissue and the edges of nuclei can be just as red. A
  red blood cell (7 um) is about 30 pixels in a 224 px tile of 256 um; 15 is half of one.
- **`filters.min_he_fraction`** removes tiles in which less than this share of pixels is
  pink/red/purple (grey, black, blue/green-only and glass tiles have ~0, tumour tiles mostly > 0.5; 0.1
  removes about 4% of ordinary tiles). `min_tissue` counts any non-white pixel as tissue.

## Mask or drop

`docs/tile-quality-config.yaml` masks what is not tissue and drops a tile for two reasons only:

```yaml
filters:
  pen_mask: {blue_teal: true, black_lines: true}  # set to white: pen ink, black fibres and lines
  min_tissue_after_masking: 0.25   # `too little tissue`: less than 25% of the tile is neither glass nor masked
  tile_quality:                    # `blurred`: the only quality rule left on
    {min_texture: 1.7, max_black: null, max_flat: null, min_white_point: null, red_wash: false, black_line: false, max_blue_ink: null}
```

- Tissue is judged in the filter step, with the masks the extract step will use, so a sample of N tiles comes from
  tiles that have enough tissue. Blood counts as tissue. On six slides, 0.55 dropped 30% of the tiles the old rules
  kept, many of them good glands at a tissue edge; below 0.25 there are mostly slivers next to glass.
  `<slide>.tiles.csv` has the share as `tissue`.
- `pen_mask.black_lines` finds fibres by colour, not only darkness: they are neutral grey, dense nuclei are purple.
  Thresholds were set on LNM_A0081 and checked on five other slides.
- The stain estimate leaves out masked fibres too.
- Coloured washes, folds and flat fluid have no mask yet, so such a tile stays unless it is also blurred. The
  colour rules below can still be turned on to drop them.

## A model instead of the ink rules (experiment)

`scripts/train_ink_model.py` trains a small model to mark ink, folds and debris from the corrections made in QuPath's
Tile review tab, and compares it with the rules on patients and on hospitals it hasn't seen:

```bash
python scripts/train_ink_model.py --config docs/tile-quality-config.yaml
```

The report, a picture of the worst mistakes and the model go to `~/tile-reviews/ink_model/`. No step uses the model yet.
What to correct for it:

- It only finds what it has seen: correct every pen colour, and fibres and folds, on at least 3 patients each, better
  from different hospitals.
- Also check tiles where nothing should be marked: blood, dark tissue, and tiles where the rules are wrong (erase that).
- Look at the whole tile. A stroke left unmarked teaches the model that ink is tissue.

## Tile size

`preprocessing.tile_size_px` is the size of the image the extractor gets. It should be what the extractor takes:

| extractor | takes | `tile_size_px` |
|---|---|---|
| `conch1_5`, `conch` | 448 px | 448 (tiles of 224 px are enlarged, so half the detail is lost) |
| `uni2`, `virchow2` | 224 px | 224 (larger tiles are shrunk again, so they give nothing) |

`docs/tile-quality-448-config.yaml` is `docs/tile-quality-config.yaml` with 448 px tiles. The tissue in a tile
(`tile_size_um`) stays the same.

The rules (ink, glass, red blood cells, blur, texture, stain estimate) were tuned at 224 px. For larger tiles they look at
a copy of 224 px, and what they mark is enlarged (`slides/rules_size.py`). So the same tiles are kept: on six slides 1346
at 224 px and 1347 at 448 px. Tiles of up to 224 px, their caches and their runs are not affected. Larger tiles need a
tile cache of their own, so every slide is tiled again once.

## Tile-quality rules

Artefact tiles (smears, flat fluid, washes, fibres, heavy ink) are removed by a few named thresholds on the
raw tile, so every removal has one reason and one number. Defaults come from reviewing the top-attributed tiles
of the 219-patient LNM set; none removed a tile it should keep in the sample checked. On LNM_A0081 `black ink` and
`black line` do drop good tissue with a fibre across it, which `pen_mask.black_lines` masks instead.

```yaml
filters:
  min_he_fraction: 0.2        # at least 20% pink/purple pixels (mostly-empty glass is dropped)
  tile_quality: {}            # the rules below, at their defaults; set a threshold to null to turn it off
  pen_mask: {blue_teal: true} # also whiten blue/teal ink found per tile (needs sample_then_extract)
  max_white: 0.9              # after masking: drop tiles that are 90%+ white (needs sample_then_extract)
```

| reason | measurement (raw tile) | drops tile when |
|---|---|---|
| `black ink` | share of very dark, near-neutral pixels | above 0.005 |
| `blurred` | mean fine-detail energy inside the stained region (`texture`) | below 1.7 (tissue 4-20, smears 1-2.5) |
| `flat colour` | share of pixels within 28 grey levels of the median colour (`flat`) | above 0.9 |
| `dark wash` | 99th percentile of the brightest channel (`white_point`) | below 165 (normal 208-255) |
| `red wash` | deep red share, purple share, green white point | red > 0.5, purple < 0.02, green p99 < 170 |
| `blue ink` | share covered by `blue_teal_ink` | 0.45 or more (less is whitened with `pen_mask.blue_teal`) |
| `black line` | strictly neutral very dark structure: share, length | share 0.0015 or more and 14 px long |

- The filter step removes these tiles before sampling, so a sample of N tiles comes from tiles that passed. With
  `save_visualisations`, the filter step also writes `<slide>.tiles.csv` next to the overview: one row per tile
  (`x`, `y` in slide micrometres, `reason`, and the measurements taken) for inspecting decisions in other tools.
- `filters.max_white` is judged on the tile as the model sees it. A tile it drops stays in the bag as a padding row
  (`mask` false, zero features), so bag sizes and tile indices do not change. A slide-level pen mask can blank a whole
  tile that looks like tissue in the raw image; no check on the raw tile finds that.
- None of these settings change the identity of existing runs when they are off.

## Outputs: experiments and runs

Results are organised as `<output_dir>/<experiment>/<run>/`. An **experiment** is
a question (e.g. "which sampling method?"); a **run** is one answer to try (one
sampling method, one model). A single run is just an experiment with one run.

```
<output_dir>/
`-- sampling_comparison/              the experiment
    |-- README.md                     index of its runs
    |-- shared/                       work every run reuses (done once)
    |   |-- tile_positions/T/            tile positions, one file per slide
    |   |-- patient_positions/G/         all tile positions of a patient
    |   |-- slide_features/E/T/          extract_then_sample: per-slide features
    |   |-- patient_features/E/G/        extract_then_sample: patient features
    |   `-- overviews/tiles/T/           tile thumbnails
    |-- entropy/                      one run
    |   |-- config.yaml                  what the run was made with
    |   |-- README.md                    steps in order, and where everything is
    |   |-- sampled_positions/           sample_then_extract: the sampled tiles
    |   |-- sampled_features/            extract_then_sample: the sampled tiles
    |   |-- features/                    training bags: one per patient
    |   |-- embeddings/<encoder>/        one embedding per patient (with an encoder)
    |   |-- overviews/                   sampling thumbnails (save_sampling_visualisations)
    |   `-- logs/                        worker logs
    `-- random/ ...
```
T = tiling settings (e.g. `256um_224px_3fa91c`), G = `T_gap1` (T plus the combine
settings), E = the extractor. The shared folders are keyed by the settings that
shape them, so runs of one experiment can differ in tile size or extractor and
still share what they can. `pipeline.run` names the run folder; without it the
name is derived (`<extractor>-<sampling>`, e.g. `conch1_5-first_n-8192`).
`pipeline.experiment` is required, so runs can't land in the wrong experiment by
accident.

Each run's **README.md** is generated from its config: it draws the steps in
order with the settings each uses and where its output goes, and shows the run's
folder tree. `config.yaml` is the run's configuration (without hosts, locking and
`--steps`). Run it again with `stamp -c <run>/config.yaml preprocess`; finished
work is skipped.

**A run folder is for one set of results.** If it already holds a `config.yaml`
with different result-shaping settings (sampling incl. the seed, tile settings,
extractor, order, gap), the run is rejected before anything is written: give it
another `run` name. Adding an `encoder` to an existing run is fine (embeddings go
in `embeddings/<encoder>/`).

What another run of the same experiment reuses: everything in `shared/` whose
settings match. Another `n_tiles`/`strategy` redoes only sampling and extraction;
another `extractor` redoes extraction (tile positions and the STAMP tile cache are
shared); changing tile size or cutoffs starts from the slides (the tile cache is
keyed the same way). Another *experiment* shares nothing but the tile cache.

**Using every tile.** TITAN's memory grows quickly with the number of tiles, so
by default the bag is capped by sampling. To use all of a patient's tiles, turn
sampling off and chunk the encoding:

```yaml
pipeline:
  sampling: {enabled: false}
  encoder: titan
  encoding: {chunk_size: 8192, seed: 0}
```

A patient with more than `chunk_size` tiles is split into random chunks of
(nearly) equal size, each chunk is encoded, and the chunk embeddings are
averaged, so every patient still gets one embedding of the encoder's size
(768 for TITAN). Patients that fit in one chunk are encoded whole. With sampling
on, it is applied first and the sampled bag is chunked. Chunked embeddings go in
their own folder (`.../chunk8192-seed0/`) and record `n_chunks`. The tiles of a
chunk are a random subset spread over the whole patient, so TITAN sees them at
their usual positions with gaps between them.

**One embedding per slide, then combine them.** To encode each slide on its
own (e.g. four TITAN embeddings for a patient with four WSIs) and combine them:

```yaml
pipeline:
  encoder: titan
  encoding:
    slide_aggregation: mean      # mean | max | concat
    # max_slides: 6              # concat only: slots per patient, zero-padded
```

- `mean`: the average of the slide embeddings, `max`: the element-wise maximum
  (both 768 numbers for TITAN), `concat`: the slide embeddings one after the
  other in slide-id order, zero-padded to `max_slides` slides (`6 * 768`
  numbers). `max_slides` must be at least the largest number of slides of any
  patient; the run logs that number and refuses to start if it is too small.
  Which slot a slide gets carries no meaning across patients, so concatenation
  suits small, fixed slide counts best.
- The per-slide embeddings are written once to `slide_embeddings/...`
  (`slide_feats`: one row per slide, plus `slide_ids`); the `aggregate` step then
  writes the patient embeddings to `embeddings/.../slides_<method>/`. Trying
  another method reruns only `aggregate`: change `slide_aggregation` and run
  again, nothing is re-encoded.
- A slide's tiles use the slide's own coordinates. With `chunk_size`, chunking
  happens within each slide (chunk embeddings averaged), so sampling off plus
  chunks gives every tile of every slide.

**Encoding needs a compatible extractor.** An `encoder` only accepts features
from certain extractors (TITAN: `conch1_5`). With any other extractor the run
logs a warning and skips the `encode` step; asking for `--steps encode`
explicitly is an error.

**Intermediate files are kept** (`keep_intermediates: true`, the default), which
is what makes the sharing possible. Set it to `false` to save disk: a stage's
file is then deleted once the next stage has written its own, so only the latest
finished stage remains (plus training bags, embeddings and overviews), and a run
with other settings starts again from the slides. Rerunning the same
configuration still skips everything done. In `extract_then_sample` the
slide features are the big files.

Every `.h5` above (except the embeddings) is a *bag*; `data/bags.py` documents
the format. In short: `feats (N, D)`; `coords (N, 2)` in µm, with the patient's
slides laid side by side; `coords_slide` (position on the tile's own WSI);
`slide_idx`; `tile_idx`; `mask` (False on zero-padding rows); attributes
`label`, `group_key`, `patient_id`, `hospital`, `slides`, `sampling`,
`extractor`, `tile_size_um`, `tile_size_px`. They are also valid STAMP feature
files, so `stamp encode_slides` and STAMP training can read them.

## Sampling

`first_n` sorts each slide's tiles in raster order (top-to-bottom, then
left-to-right) and takes the first `n_tiles // n_slides` from each slide. With
`redistribute: true`, quota a small slide can't use goes to the patient's other
slides.

`random` takes a seeded uniform sample from each slide.

`tissue` keeps the tiles with the least background: each tile is scored by the
share of its pixels that are not background (grey value below
`background_cutoff`, default 220), and each slide's best `n_tiles // n_slides`
tiles are kept, ties broken at random (`seed`). It reads the tile images from
the tile cache, which costs about one pass over the cached tiles of every slide
that has more tiles than its quota. Slides that fit entirely aren't scored.

More strategies (all keep each slide's quota of tiles, in raster order; `seed`
makes them reproducible):

| strategy | how it picks tiles | needs |
|---|---|---|
| `spatial` | divides the tissue into a grid (`spatial_cell_tiles`, default 8 tiles per side) and samples from each cell in proportion to its tile count | positions |
| `entropy` | the tiles with the highest grey-level (Shannon) entropy | tile images |
| `texture` | k-means on GLCM texture statistics (contrast, dissimilarity, homogeneity, energy, correlation); keeps the tile nearest each of `quota` cluster centres | tile images |
| `yottixel` | Yottixel's mosaic: RGB-histogram k-means (`color_clusters`, default 9), the quota shared among the colour clusters by size, then spatial k-means inside each; keeps the tile nearest each spatial centre | tile images |
| `conch_kmeans` | k-means on the (L2-normalised) tile features into `quota` clusters; keeps the tile nearest each centre | `conch1_5` features |

**Where each strategy can run.** The config is rejected at load time otherwise:
position-only strategies (`first_n`, `random`, `spatial`) work anywhere; image
strategies (`tissue`, `entropy`, `texture`, `yottixel`) read the tile cache, so
they work in both orders but not with `slide_feat_dir` (imported features have no
tile cache); `conch_kmeans` needs features before sampling, so only
`order: extract_then_sample`, and the extractor must be `conch1_5`.
`conch_kmeans` uses mini-batch k-means (full k-means with thousands of clusters on
768-d embeddings is too slow), and cost grows with the quota.

To add a strategy, see `steps/sample.py` and `steps/sampling_methods.py`.

## Running on several machines

List the machines in the config:

```yaml
pipeline:
  workers:
    hosts: [lab01, lab02, lab03]
    activate: source /home/mason/masters/STAMP/.venv/bin/activate
```

Then, from your own machine:

```bash
stamp -c config.yaml workers start                  # a worker on every host
stamp -c config.yaml workers start --hosts lab04    # add a machine later
stamp -c config.yaml workers start --steps tile     # e.g. only tile for now
stamp -c config.yaml workers status                 # progress per step, workers per host
stamp -c config.yaml workers stop                   # stop cleanly (or --force)
```

Each host runs `stamp worker` in a detached `screen` session, so it keeps going
after you disconnect; `screen -r` on the host shows it, and its log is in
`<output_dir>/logs/<host>.log`. Starting a host that already has a worker for
this run does nothing.

There is no queue or server. All workers run the same steps and share the work
through lock files: each slide or patient is claimed with `<output>.lock`
(refreshed while its owner works), so no two machines do the same item. A step
whose inputs are still being produced elsewhere waits for them. A stopped
worker releases its lock; a crashed one's lock goes stale after
`coordination.lock_stale_after_s` and another worker takes the item over.
Errors leave `<output>.failed` with the traceback; delete it, or set
`coordination.retry_failed: true`, to retry.

On shared lab machines a worker won't start while someone else is logged in,
and stops cleanly if someone logs in later (`yield_to_other_users`, using
`who`). Its unfinished item is left for the other workers.

Requirements: passwordless SSH (keys) to every host, `screen` on every host,
and the same paths everywhere (config file, `wsi_dir`, `output_dir`,
`cache_dir`), e.g. a network-mounted home folder. `stamp worker` can also be
run by hand, or by any other job launcher.

## Code structure

```
stamp/preprocessing/
├── __init__.py, config.py, tiling.py, extractor/   STAMP's per-slide preprocessing
├── pipeline/   how the steps fit together
│   ├── config.py     the `pipeline:` config section; which steps are valid
│   ├── plan.py       which files each step reads and writes, for each order
│   ├── run.py        entry points: run_pipeline_, run_pipeline_worker, pipeline_progress
│   └── cli.py        `stamp workers start|status|stop`
├── steps/      one module per step, plus models.py (loading extractors/encoders)
│   └── tile, import_slides, extract, combine, sample, encode
├── data/       what the steps exchange
│   ├── bags.py       the tile bag (HDF5 format documented at the top)
│   ├── clinical.py   clinical table -> patients and slides
│   └── files.py      atomic file writing
└── slides/     slides and tiles, on top of STAMP's tiler
    └── wsi.py, geometry.py, tile_cache.py, filters.py, pen_mask.py, overview.py

stamp/distributed/   running work on several machines (not preprocessing-specific)
├── workqueue.py      runs a step: lock files, waiting for inputs, failure markers
├── progress.py       how far a step has got, from its outputs
├── worker.py         a job as one of several workers; clean stop; leaving shared machines
├── presence.py       who else is logged in
├── remote.py         start/check/stop workers over SSH
└── config.py
```

The top-level `.py` files in `stamp/preprocessing/` are STAMP's. STAMP hashes
exactly those files (not subfolders) to name feature folders, so the pipeline
lives in subfolders and can change without renaming your feature folders.

Each step module has the same shape: a settings object, pure functions that
work on `Bag`s in memory (`combine_slide_bags`, `sample_bag`,
`extract_features`, ...), and `run(item, inputs, output)`. Steps don't know about
each other or about other machines; `pipeline/plan.py` connects them and
`distributed/workqueue.py` runs them.

## Upgrading: the brightness filter was misaligned (tiling version 2)

Up to tiling version 1, `brightness_cutoff` could judge a tile by its neighbour's
pixels, mostly towards the right and bottom of a slide: some tissue tiles were dropped
and some glass was read for nothing. Slides are re-tiled automatically (the cache key
includes `tiling.py`'s hash), into new shared folders. A run folder made before the
fix rejects new results: use another `pipeline.run` name. Old and new features
should not be compared or trained on together. Old cache zips are no longer read and
can be deleted.

## Tests

```bash
pytest tests/preprocessing tests/distributed
```

Synthetic slides and small fake models, so no weights or GPU are needed. The
SSH tests use stand-in `ssh` and `screen` scripts.
