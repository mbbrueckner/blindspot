# blindspot

Obstacle warnings for blind pedestrians from a single chest-mounted camera and monocular depth estimation
(computer vision lab project, FSU Jena).

## Package structure

```
src/blindspot/
  core.py            shared data types: Sample (with tags), Intrinsics, Obstacle, Alert
  device.py          device selection (cuda, mps, cpu), synchronization, peak memory; the only
                     module with GPU-specific code
  data/              data foundation (WP 1.x), every loader returns Sample objects
    sanpo.py           SANPO loader (WP 1.2)
    stray.py           Stray Scanner loader for our iPhone recordings (WP 1.3)
    recordings.py      recording names, validation and manifest (WP 1.3)
    datasets.py        loads SANPO and iPhone data with frame subsampling and tags
    calibration.py     camera intrinsics from chessboard photos, intrinsics scaling (WP 1.1)
    annotations.py     obstacle annotation JSON, attached to samples by frame_id (WP 1.4)
    masks.py           obstacle boxes from SANPO panoptic masks (WP 1.4)
    splits.py          train/val/test splits on session level (WP 1.4)
  models/            depth models (WP 2.1), chosen in the final comparison (docs/models.md)
    base.py            common interface DepthModel.predict(rgb, intrinsics) -> depth
    registry.py        short names, groups (candidates, reference, camera, ...), lazy construction
    zipdepth.py, unidepth.py, metric3d.py   candidates for fine-tuning
    da3.py             DA3 Metric Large: accuracy reference and teacher
    constant.py        constant 6 m lower bound
  scaling/           metric scale without ground truth (WP 2.2)
    ground.py          ground scaling: RANSAC ground plane + camera height (metric models), disparity
                       scale and shift from the ground and gravity (relative models), fallback per sequence
  alerts/            alert logic (WP 3.1)
    corridor.py        walking corridor in 3D and alerts per image third
    naive.py           naive baseline without corridor
  eval/              evaluation framework (WP 5.1, 2.1)
    metrics.py         depth error (per depth range, binned by distance), alert metrics, latency
    alignment.py       raw, ground, median and affine alignment (the last two are an oracle)
    timing.py          latency with warm-up and device synchronization, peak memory
    cache.py           prediction cache (results/cache/<model>/<frame>.npy, float16)
    runner.py          variants (rgb, intrinsics) -> (depth, alerts); runs models and fills the cache
    scoring.py         metrics from the cache, grouped by model, dataset, range and scene tag
    export.py          all numbers of a run as one long-format CSV
    pipeline.py        one run: data -> predictions -> metrics -> figures and CSV; presets
  viz/               performance figures (matplotlib, optional): plots.py, style.py
  train/             fine-tuning (WP 2.3)
    finetune.py        augmentation, loss, validation and training loop for ZipDepth
    upstream.py        the same with the ZipDepth authors' trainer, for comparison
scripts/             thin command line entry points
  run_eval.py          the evaluation (one command, see below)
  predict.py           fills the cache from a separate model environment
  finetune.py          fine-tunes ZipDepth to metric depth, saves the best checkpoint
  check_recordings.py  checks names, manifest and frame alignment of the iPhone recordings
  setup_model_envs.sh  creates the separate environments for UniDepth and DA3
  make_splits.py       session-level SANPO splits into planning/splits/
  make_annotations.py  obstacle annotation JSON from SANPO masks into planning/annotations/
  download_iphone.py   our recordings from the private Hugging Face dataset into data/iPhone/
  upload_iphone.py     packs, checks and uploads new recordings, pins the new dataset revision
  pack_recordings.py   packs the depth and confidence PNGs of a recording into depth.zip
  download_sanpo.py, calibrate.py
tests/               pytest with synthetic data and dummy models (no torch, no network, no weights)
```

`data/`, `results/` and `envs/` in the repository root are git-ignored. Datasets, model weights and
results are never committed. Weights are cached in `~/.cache/blindspot/weights` (override with
`BLINDSPOT_WEIGHTS`), Hugging Face and torch hub use their own caches.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/). The core (loaders, metrics, alert logic) only
needs numpy, OpenCV and Pillow; everything else is an extra:

| Extra | Contents |
|---|---|
| `models` | torch, torchvision, timm and mmengine (Metric3D) |
| `github` | ZipDepth from GitHub (pinned commit) |
| `viz` | matplotlib for the figures |
| `hub` | huggingface-hub to download our recordings |
| `video` | PyAV, fallback decoder if OpenCV cannot read the HEVC videos |

**Linux PC with NVIDIA GPU** (final numbers):

```bash
uv sync --all-extras          # torch from PyPI ships with CUDA
uv run pytest                 # tests
```

**MacBook (Apple Silicon)**:

```bash
uv sync --all-extras          # torch from PyPI supports MPS
export PYTORCH_ENABLE_MPS_FALLBACK=1   # operators without an MPS kernel fall back to the CPU
uv run python scripts/run_eval.py --preset smoke
```

The device is chosen automatically (CUDA, then MPS, then CPU) or with `--device`. Nothing needs CUDA;
xFormers and TensorRT are not used. The Mac path is not tested; the CPU path is.

UniDepthV2 and Depth Anything 3 Metric need their own environments (conflicting pins, see
[docs/models.md](docs/models.md)): `bash scripts/setup_model_envs.sh`.

## Own recordings (WP 1.3)

The recordings live in the private Hugging Face dataset
[`blindspot-fsu/iPhone-data`](https://huggingface.co/datasets/blindspot-fsu/iPhone-data). Log in once with an
account in the `blindspot-fsu` organization and download them to `data/iPhone/`:

```bash
uv run --extra hub hf auth login                                   # once, token with read access
uv run --extra hub python scripts/download_iphone.py               # all recordings, pinned revision
uv run --extra hub python scripts/download_iphone.py --split test  # only one split (needs the manifest)
```

The script downloads the revision pinned in `HF_REVISION` (`src/blindspot/data/recordings.py`), so every
evaluation sees the same data; `--revision main` gets the newest state. A re-run only downloads changed
files. Files deleted or renamed on the Hub stay on disk, so delete such folders by hand.

Every recording is a Stray Scanner export in `data/iPhone/<recording>/` (`rgb.mp4`, `odometry.csv`,
`camera_matrix.csv`, `imu.csv` and the PNG folders `depth/` and `confidence/`). In the dataset the PNG
folders are packed into `depth.zip`, which holds the same files byte for byte (two PNGs per frame would mean
about 750 files per minute of recording). The loader reads `depth.zip` if it exists, otherwise the folders.
To add recordings, copy the exports to `data/iPhone/` (named as below), add a row per recording to
`recordings.csv` and run:

```bash
uv run --extra hub python scripts/upload_iphone.py         # plan: packs and checks the new recordings
uv run --extra hub python scripts/upload_iphone.py --yes   # uploads them and pins the commit in HF_REVISION
git add src/blindspot/data/recordings.py && git commit -m "chore: pin iphone dataset with new recordings"
```

The upload script only adds recordings that are not in the dataset yet (with `recordings.csv`); it never
changes uploaded ones and refuses to change their split. `--remove` deletes the PNG folders after the upload;
`scripts/pack_recordings.py` packs without uploading. Every folder is named

```
<env>_<scene>_<light>_<obstacles>_<nn>        e.g. out_sidewalk_day_bollard-bike_01
```

| Part | Allowed values |
|---|---|
| `env` | `in`, `out`, `trans` |
| `scene` | `corridor`, `room`, `stairs`, `door`, `sidewalk`, `street`, `square`, `park`, `platform`, `underpass`, `garage`, `terrace` |
| `light` | `day`, `dusk`, `night`, `artificial`, `backlight` |
| `obstacles` | one or more of `pole`, `bollard`, `bike`, `bin`, `sign`, `person`, `car`, `glass`, `step` (also stairs), `branch`, `furniture`, `wall`, `plant`, `door`, `none`, joined with `-` (`none` alone) |
| `nn` | two digits, `01`, `02`, ... |

The parts become tags of every frame; the evaluation groups metrics by them. Folders with other names
are skipped and listed in the log. The manifest `recordings.csv` in the dataset root (optional, downloaded to
`data/iPhone/recordings.csv`) adds more:

```
recording,split,camera_height_m,weather,original_name,notes
out_sidewalk_day_bollard-bike_01,test,1.35,cloudy,1b8a88dae2,
```

`split` is `test` or `train`; with a manifest, the evaluation uses the `test` recordings only. `test`
recordings are never used for training or checkpoint selection; `train` recordings come from other places. Check the
folder with `uv run python scripts/check_recordings.py data/iPhone`.

Loader details: depth is millimeters at 256x192, only ARKit confidence 2 is kept, intrinsics come per frame
from `odometry.csv` (fallback `camera_matrix.csv`). Image, depth and intrinsics share one pixel grid,
3 x the LiDAR resolution (768x576): the image is downsampled, the depth upsampled with nearest neighbor.
The videos decode with one frame fewer than there are depth maps; the missing frame is the *first* one
(checked by correlating camera rotation with image motion), so video frame `k` belongs to depth frame
`k + 1`. LiDAR depth is unreliable on glass, at night and beyond about 5 m.

## Running the evaluation

```bash
# Smoke run: 3 SANPO frames + the first own recording (every 30th frame, at most 5), models of the main env
uv run python scripts/run_eval.py --preset smoke

# SANPO test split (planning/splits/sanpo_real_test.txt): 20 sessions with masks, 10 frames each (once)
uv run python scripts/download_sanpo.py --kind real --split test --masks --sessions 20 --stride 2 --max-frames 10 --yes
# Obstacle annotation from the masks (already versioned in planning/annotations/, only needed after changes)
uv run python scripts/make_annotations.py --root data/sanpo/real --split planning/splits/sanpo_real_test.txt \
    --out planning/annotations/sanpo_real_test.json

# Full run: the SANPO test split with its annotation + all own test recordings (every 10th frame), all models
bash scripts/setup_model_envs.sh                                         # once
envs/unidepth/bin/python scripts/predict.py --models unidepth2_s --preset full
envs/da3/bin/python scripts/predict.py --models da3m_l --preset full
uv run python scripts/run_eval.py --preset full --run-name final_comparison

# Variants
uv run python scripts/run_eval.py --preset full --models main --datasets iphone --device cpu
uv run python scripts/run_eval.py --preset smoke --models baseline        # constant 6 m lower bound
uv run python scripts/run_eval.py --list-models
```

Results of a run go to `results/<run-name>/` (default `<preset>_<date>_<time>`):

| File | Contents |
|---|---|
| `metrics.csv` | every number in long format (`dataset, model, variant, range, metric, value`): depth error per alignment and range, performance, ground scaling, alerts; filter or pivot it in a spreadsheet |
| `figures/` | per dataset, each as PNG (slides) and PDF (LaTeX): accuracy vs. speed, raw vs. scaled, accuracy by distance range, error over distance (models from `highlight` in the config), day/night and indoor/outdoor (own recordings) |

Predictions are cached in `results/cache/<model>/` (float16), so a second run only recomputes metrics,
figures and the CSV (seconds). `--recompute` ignores the cache. A model that fails to load or run is listed
with its reason and the run continues.

What is measured: AbsRel, RMSE and δ1 per depth range (0-1, 0-2, 2-5, 5-10 m, all) with four alignments
(`raw` for metric models; `ground`, the ground scaling of WP 2.2, for all models; `median` and `affine` use
the ground truth and are an oracle upper bound), how well ground scaling worked (fit rate, fallbacks, scale
error against the oracle, plane pitch against the measured gravity),
AbsRel binned over distance, parameters, load time, latency (mean, p95, FPS, after warm-up, device
synchronized) and peak memory, and alert metrics (recall, false alarm rate, direction, distance error) of
"metric model + corridor" and "+ naive baseline", raw and ground-scaled, once obstacle annotations exist.

Ground scaling uses the camera height from the manifest (`camera_height_m`, otherwise `--camera-height`,
default 1.30 m) and the gravity direction from the camera poses (ARKit for the iPhone recordings,
`camera_poses.csv` for SANPO; without them a level camera is assumed). Its parameters
are `GroundConfig` in `blindspot/scaling/ground.py`.

## Fine-tuning (WP 2.3)

```bash
uv sync --extra models --extra github
uv run python scripts/finetune.py --out results/ft/zip_01.pt \
    --extra-train-root data/sanpo/synthetic --extra-val-root data/sanpo/synthetic_val
# Evaluate against the pretrained model (use a new name per training run: predictions are cached by name)
uv run python scripts/run_eval.py --preset full --finetuned zip_01=results/ft/zip_01.pt --models zipdepth,zip_01
```

Checkpoints are chosen by the validation error averaged over SANPO and our recordings (the last 20 % of each
training recording, `--iphone-val-fraction`). Experiment switches: `--cosine`, `--iphone-share`, `--near-weight`,
`--grad-weight`, `--grad-synthetic-only`, `--warmup`, `--freeze-encoder`, `--lr`; `--upstream` trains with the
ZipDepth authors' trainer instead (see `train/upstream.py`).

The synthetic frames behind `data/sanpo/synthetic*` are listed in
`planning/splits/sanpo_synthetic_selection.tsv`; `download_sanpo.py` cannot fetch such a list yet. Training
refuses SANPO sessions of any test split.

So far only ZipDepth can be fine-tuned. Its relative disparity is read as metric inverse depth
(`1 / (scale * d + shift)`, fitted once to the pretrained model), so the checkpoint predicts meters. The
network predicts for a canonical focal length and the result is rescaled with the intrinsics of the camera. Our iPhone test recordings are
never used: `--iphone-root` loads only recordings with `split = train` in the manifest.
