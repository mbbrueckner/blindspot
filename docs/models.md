# Depth models

The models in `src/blindspot/models/`, why we kept them and what we found while integrating them. As of
03.12.2026. Short names and groups: `uv run python scripts/run_eval.py --list-models`.

## Overview

| Name | Model | Role | Type | uses K | Params | Environment | Source (pinned) |
|---|---|---|---|---|---|---|---|
| `zipdepth` | ZipDepth Base | candidate | relative (disparity) | no | 6.1 M | main (extra `github`) | GitHub `fabiotosi92/ZipDepth@91f3fd2` |
| `unidepth2_s` | UniDepthV2 ViT-S | candidate | metric | yes | 34.2 M | `envs/unidepth` | HF `lpiccinelli/unidepth-v2-vits14`, code `lpiccinelli-eth/UniDepth@8d8cfe4` |
| `m3d_s` | Metric3D v2 ViT-S | candidate | metric | yes | 37.5 M | main | torch hub `yvanyin/metric3d@eb5b6fa` |
| `da3m_l` | Depth Anything 3 Metric Large | reference, teacher | metric | yes | 334 M | `envs/da3` | HF `depth-anything/DA3METRIC-LARGE`, code `ByteDance-Seed/Depth-Anything-3@3d835ec` |
| `constant` | Constant 6 m | lower bound | metric | no | – | main | none |

Groups: `candidates` (the three small models we fine-tune), `reference` (`da3m_l`), `baseline`
(`constant`), `camera` (use our focal length), `metric`, `relative`, `main` (run in the main environment),
`all`.

## Model selection (final comparison, 03.12.2026)

We compared 14 pretrained models on the SANPO test split (20 sessions, 200 frames with obstacle annotation)
and all own iPhone test recordings (every 10th frame, 483 frames). Runs: `results/final_comparison/` (all 14
models) and `results/final_comparison_v2/` (the four kept models, with gravity on SANPO from
`camera_poses.csv` and frames without depth counted with δ1 = 0); the numbers of the dropped models below are
recomputed from the cached predictions with that code. Criterion: δ1 with ground scaling (no ground truth at
run time) on our own recordings, mainly up to 5 m, against latency and size. Latency is measured on an RTX
5070 Ti.

| Model | iPhone all | iPhone 0–2 m | iPhone 2–5 m | SANPO all | SANPO 0–2 m | Latency | Params |
|---|---|---|---|---|---|---|---|
| **DA3 Metric L** | **0.80** (raw 0.86) | 0.75 | 0.82 | 0.83 | 0.64 | 25 ms | 334 M |
| Metric3D L | 0.79 | 0.76 | 0.82 | 0.87 | 0.78 | 330 ms | 412 M |
| **Metric3D S** | **0.69** | 0.61 | 0.77 | 0.83 | 0.60 | 59 ms | 38 M |
| MoGe-2 S | 0.68 | 0.62 | 0.71 | 0.71 | 0.63 | 42 ms | 35 M |
| **UniDepthV2 S** | **0.66** | 0.58 | 0.77 | 0.34 | 0.26 | 15 ms | 34 M |
| Depth Pro | 0.64 | 0.59 | 0.67 | 0.42 | 0.34 | 307 ms | 952 M |
| DA3 S (relative) | 0.55 | 0.41 | 0.75 | 0.59 | 0.50 | 13 ms | 34 M |
| DA2 S (relative) | 0.55 | 0.42 | 0.74 | 0.60 | 0.34 | 19 ms | 25 M |
| DA2 Metric Indoor S | 0.52 | 0.45 | 0.60 | 0.66 | 0.48 | 17 ms | 25 M |
| **ZipDepth** (relative) | **0.51** | 0.35 | 0.73 | 0.55 | 0.28 | 4 ms | 6 M |
| MiDaS S (relative) | 0.47 | 0.30 | 0.66 | 0.55 | 0.30 | 6 ms | 21 M |
| YOLO26n-Depth | 0.46 | 0.39 | 0.57 | 0.69 | 0.48 | 6 ms | 6 M |
| ZoeDepth | 0.38 | 0.39 | 0.39 | 0.43 | 0.46 | 70 ms | 345 M |
| DA2 Metric Outdoor S | 0.08 | 0.02 | 0.16 | 0.44 | 0.10 | 17 ms | 25 M |

In the first run SANPO had no gravity, so ground scaling of relative models assumed a level camera while the
chest camera looks 5-23 degrees down: δ1 0.11-0.13 for all relative models despite more than 93 % successful
fits (DA2 S with the oracle affine alignment: 0.95). With the camera poses this is fixed; on the phone the IMU
provides gravity. Counting frames without depth costs ZipDepth 0.01 on our recordings (10 of 474 frames, before
the first valid fit of a recording).

On our recordings the Pareto front of accuracy against GPU latency is ZipDepth, DA3 S, UniDepthV2 S and DA3
Metric L. We keep three small candidates for fine-tuning and one large reference:

- **ZipDepth:** the smallest and fastest model by far (6 M parameters, 4 ms, 98 MB memory), the natural
  candidate for the phone. With ground scaling almost as good as DA2 S, DA3 S and DA2 Metric Indoor S
  (0.51 against 0.52–0.55, 0.55 on SANPO like the other relative models) at a third to a fifth of their
  latency. Its depth structure is good (oracle
  affine δ1 0.88 on iPhone, 0.91 on SANPO); what is missing is the scale, which fine-tuning on metric
  labels can add. Weak point: near range (0.35 up to 2 m).
- **UniDepthV2 S:** the fastest metric model with good accuracy (0.66 at 15 ms), on the Pareto front. Its
  weakness on SANPO is a scale bias, not the structure (raw 0.20, oracle median 0.96): the predicted
  scale lies outside the plausible range of the ground fit (0.5–1.6), so 59 % of the fits are rejected.
  That is exactly what fine-tuning corrects.
- **Metric3D S:** not on the Pareto front (DA3 Metric L is faster and more accurate on the GPU), but the most
  robust small model: good on both datasets (0.69 / 0.83) and already usable without scaling on SANPO
  (raw 0.80). With 38 M instead of 334 M parameters it is likely faster than DA3 Metric L on the phone.
- **DA3 Metric L** (reference, not fine-tuned): the most accurate model on our recordings, too large for the
  phone. It is the upper bound and the teacher: it produces metric pseudo-labels on any number of own videos
  for fine-tuning the small models (ZipDepth needs metric labels to learn a scale).

DA3 S is on the Pareto front but dropped: only +0.04 δ1 over ZipDepth on our recordings (+0.06 up to 2 m) at
three times the latency and five times the size. On SANPO it is clearly better in the near range (0.50 against
0.28 up to 2 m), which is the main argument for it.
Metric3D L and Depth Pro are too slow (> 300 ms), MoGe-2 S is dominated by Metric3D S except for latency, and
the rest is clearly less accurate. Their wrappers (MiDaS, Hugging Face, YOLO, MoGe) are in the git history
before the commit that removed them.

Two findings of the run that do not affect the choice:

- Ground scaling hurts DA3 Metric L on our recordings (raw 0.86, ground 0.80): its own scale is already
  better than the fit.
- The alert metrics on SANPO are not usable yet: even the reference (alert logic on the true depth) raises
  an alert in 151 of 154 frames without an obstacle in the path. Annotation and corridor do not match (WP 3).

## Common interface

Every model gets `predict(rgb, intrinsics)` and returns depth at the resolution of the image:

- **Metric models** return meters. Models that use the focal length get our intrinsics, converted to their
  input resolution.
- **Relative models** return disparity with unknown scale *and* shift. The wrapper divides it by its median
  and returns `1 / disparity` as pseudo-depth. Ground scaling fits scale and shift in disparity
  (`blindspot/scaling/ground.py`); the oracle alignment is affine in disparity (`blindspot/eval/alignment.py`).
  A single scale factor is not enough for relative models because it cannot remove the shift.
- No model sees the reference depth.

## Notes per model

- **ZipDepth:** ECCV 2026, University of Bologna, https://github.com/fabiotosi92/ZipDepth (paper arXiv
  2607.08771). The package contains only code with no dependency besides torch and is installed via the
  `github` extra from the pinned commit; the wrapper downloads the weights (`zipdepth_base.pth`, 27 MB) from
  the repo on first use. Preprocessing as in `zipdepth/inference/predictor.py`: shorter side 384 px, sides
  multiples of 32, RGB in [0, 1], normalization inside the network. Output is affine-invariant inverse depth.
  The weights are distilled from Depth Anything V2 Large (mind the license of the weights).
- **UniDepthV2:** gets the pinhole matrix at image resolution; the model converts it to its input size.
  It needs a constant scale factor per environment (0.92 indoors, 0.78 outdoors on median in the M1 run).
- **Metric3D v2:** The hub code assumes CUDA and mmcv. Two fixes in `src/blindspot/models/metric3d.py`, without
  changing the hub code: (1) `mono/utils/comm.py` imports `mmcv.utils.collect_env` (only used for logging); if
  mmcv is missing, a stub is registered and the config loads via `mmengine` (extra `models`).
  (2) `RAFTDepthNormalDPT5.get_bins` creates tensors with `device="cuda"` and is replaced by a version that
  uses the device of the weights. Metric3D thus runs on CUDA, CPU and (untested) MPS. xFormers is optional.
  Preprocessing as in `hubconf.py`: fit into 616x1064, pad, scale the focal length along, depth = output ·
  fx / 1000. Night hurts more than indoor/outdoor (median-scaled δ1 0.93 by day, 0.83 at night, M1 run).
- **Depth Anything 3 Metric:** metric depth = focal length · output / 300, with the focal length (mean of fx
  and fy) at the network resolution (`process_res=504`). Source: model card
  https://huggingface.co/depth-anything/DA3METRIC-LARGE. A check on a SANPO frame (raw δ1 0.985) confirms the
  formula. Equally good indoors and outdoors (raw δ1 0.86 / 0.85, M1 run).

Indoor/outdoor routing between two models is not needed: the models that use the focal length are about
equally good inside and outside, and for ZipDepth the scale comes from ground scaling anyway.

## Separate environments (UniDepth, DA3)

These two do not fit into the main environment (Python 3.14, numpy 2):

- **DA3** requires Python ≤ 3.13, `numpy<2` and xformers.
- **UniDepth** pins torch and requires xformers and triton (Linux only).

Inference needs little of this: the xformers imports of UniDepth and DA3 are guarded with `try`, and DA3 also
runs with numpy 2. So each model gets its own environment with Python 3.12, torch, the `blindspot` core
package and the model package installed with `--no-deps`, plus only the modules its inference code imports:

```bash
bash scripts/setup_model_envs.sh            # both, or: ... unidepth | da3
envs/unidepth/bin/python scripts/predict.py --models unidepth2_s --preset full
envs/da3/bin/python scripts/predict.py --models da3m_l --preset full
uv run python scripts/run_eval.py --preset full      # finds the predictions in the cache
```

`predict.py` loads the same frames as `run_eval.py` with the same preset and writes predictions and timings
to `results/cache/<model>/`. If the cache is missing, `run_eval.py` reports the model as failed (with an
install hint) and continues with the others. On the Mac, triton is missing for UniDepth; the imports are
guarded, but this is untested.

## Mac (Apple Silicon)

All wrappers choose the device through `src/blindspot/device.py` (CUDA, then MPS, then CPU) and do not require
CUDA. On the Mac, set `export PYTORCH_ENABLE_MPS_FALLBACK=1` first, so operators without an MPS kernel fall
back to the CPU. Not tested on the Mac; the CPU runs serve as a stand-in. DA3 Metric L needs more than
1.5 GB. MPS peak memory is only sampled after each frame (there is no counter as on CUDA).
