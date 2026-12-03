"""One evaluation run: load data -> predict (cached) -> score -> alerts -> figures and numbers.

Results go to ``results/<run_name>/``: ``figures/`` (PNG for slides, PDF for LaTeX) and ``metrics.csv``
(all numbers, see :mod:`blindspot.eval.export`). Predictions are cached in ``results/cache`` and shared
between runs.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from blindspot import device as dev
from blindspot.alerts import ALERT_LOGICS, CorridorConfig
from blindspot.core import Sample
from blindspot.data import datasets
from blindspot.data.annotations import apply_annotations, load_annotations
from blindspot.data.sanpo import read_session_ids
from blindspot.eval import export, scoring
from blindspot.eval.alignment import ALIGNMENTS
from blindspot.eval.cache import PredictionCache
from blindspot.eval.runner import predict_models
from blindspot.models import registry
from blindspot.scaling.ground import GroundConfig


@dataclass
class RunConfig:
    """Everything that defines a run.

    Attributes:
        run_name: Output folder name below ``results_root``.
        models: Comma-separated model and group names, see :func:`blindspot.models.registry.resolve`.
        datasets: "sanpo" and/or "iphone".
        sanpo_root: Folder with the SANPO sessions.
        sanpo_sessions: Session IDs; ``None`` uses ``sanpo_split``, else ``test_sessions.txt`` (or all).
        sanpo_split: Split file (one session ID per line), e.g. ``planning/splits/sanpo_real_test.txt``.
        sanpo_stride: Every n-th downloaded SANPO frame.
        sanpo_max_frames: Limit of SANPO frames.
        iphone_root: Folder with the iPhone recordings.
        iphone_recordings: Recording names; ``None`` uses all valid ones (filtered by split).
        iphone_split: Manifest split to use ("test"); ``None`` for all.
        iphone_max_recordings: Use only the first n recordings.
        iphone_stride: Every n-th iPhone frame.
        iphone_max_frames: Limit of frames per recording.
        iphone_scale: Grid size as a multiple of the LiDAR resolution (3 -> 768x576).
        device: "auto", "cuda", "mps" or "cpu".
        warmup: Untimed predictions per model.
        recompute: Ignore cached predictions.
        max_depth: Largest reference depth that counts (meters).
        annotations: Obstacle annotation JSON files (frame_id -> boxes).
        corridor: Parameters of the alert logic; its ``camera_height_m`` is also the camera height of
            ground scaling for frames without a measured height (manifest).
        ground: Parameters of the ground fit (WP 2.2).
        figures: Write figures (needs matplotlib).
        highlight: Models shown in the error-over-distance figure (comma-separated; missing ones are skipped).
        results_root: Parent folder of the run folders.
        cache_root: Prediction cache.
    """

    run_name: str
    models: str = "tier1"
    datasets: tuple[str, ...] = ("sanpo", "iphone")
    sanpo_root: Path = Path("data/sanpo/real")
    sanpo_sessions: Optional[list[str]] = None
    sanpo_split: Optional[Path] = None
    sanpo_stride: int = 1
    sanpo_max_frames: Optional[int] = None
    iphone_root: Path = Path("data/iPhone")
    iphone_recordings: Optional[list[str]] = None
    iphone_split: Optional[str] = "test"
    iphone_max_recordings: Optional[int] = None
    iphone_stride: int = 10
    iphone_max_frames: Optional[int] = None
    iphone_scale: int = 3
    device: str = "auto"
    warmup: int = 3
    recompute: bool = False
    max_depth: float = 10.0
    annotations: list[Path] = field(default_factory=list)
    corridor: CorridorConfig = field(default_factory=CorridorConfig)
    ground: GroundConfig = field(default_factory=GroundConfig)
    figures: bool = True
    highlight: str = "unidepth2_s,m3d_s,da2m_in_s,da2_s,zipdepth,da3m_l"
    results_root: Path = Path("results")
    cache_root: Path = Path("results/cache")


SANPO_TEST_SPLIT = Path("planning/splits/sanpo_real_test.txt")
SANPO_TEST_ANNOTATIONS = Path("planning/annotations/sanpo_real_test.json")

PRESETS: dict[str, dict] = {
    # 3 SANPO frames and the first own recording (every 30th frame, at most 5): checks the whole chain.
    "smoke": {
        "models": "tier1",
        "sanpo_max_frames": 3,
        "iphone_max_recordings": 1,
        "iphone_stride": 30,
        "iphone_max_frames": 5,
        "warmup": 2,
    },
    # The versioned SANPO test split with its mask-derived obstacle annotation (WP 1.4) and all own test
    # recordings (every 10th frame), all models.
    "full": {
        "models": "all",
        "iphone_stride": 10,
        "sanpo_split": SANPO_TEST_SPLIT,
        "annotations": [SANPO_TEST_ANNOTATIONS],
    },
}


def make_config(preset: str, **overrides) -> RunConfig:
    """Builds a run configuration from a preset plus overrides (``None`` values are ignored).

    Raises:
        KeyError: If the preset is unknown.
    """
    if preset not in PRESETS:
        raise KeyError(f"Unknown preset {preset!r}, available: {', '.join(PRESETS)}")
    values = {**PRESETS[preset], **{k: v for k, v in overrides.items() if v is not None}}
    values.setdefault("run_name", f"{preset}_{datetime.now():%Y%m%d_%H%M}")
    return RunConfig(**values)


def load_samples(cfg: RunConfig, log: Callable[[str], None]) -> tuple[list[Sample], dict]:
    """Loads all configured datasets; a missing dataset is reported and skipped.

    Returns:
        (samples, data info for the report).
    """
    samples: list[Sample] = []
    info: dict = {}
    if "sanpo" in cfg.datasets:
        try:
            sessions = cfg.sanpo_sessions
            if sessions is None and cfg.sanpo_split is not None:
                sessions = read_session_ids(cfg.sanpo_split)
            s = datasets.load_sanpo(cfg.sanpo_root, sessions, cfg.sanpo_stride, cfg.sanpo_max_frames)
            samples += s
            info["sanpo"] = {"frames": len(s), "sessions": sorted({x.tags["session"] for x in s})}
        except (FileNotFoundError, ValueError) as e:
            info["sanpo"] = {"frames": 0, "error": str(e)}
            log(f"SANPO skipped: {e}")
    if "iphone" in cfg.datasets:
        try:
            s, invalid = datasets.load_iphone(
                cfg.iphone_root,
                cfg.iphone_recordings,
                cfg.iphone_split,
                cfg.iphone_stride,
                cfg.iphone_max_frames,
                cfg.iphone_scale,
                max_recordings=cfg.iphone_max_recordings,
            )
            samples += s
            info["iphone"] = {
                "frames": len(s),
                "recordings": sorted({x.tags["recording"] for x in s}),
                "skipped_invalid_names": invalid,
            }
            if invalid:
                log(f"iPhone: skipped {len(invalid)} folders with invalid names: {', '.join(invalid)}")
        except (FileNotFoundError, ValueError) as e:
            info["iphone"] = {"frames": 0, "error": str(e)}
            log(f"iPhone recordings skipped: {e}")
    n_annotated = 0
    for path in cfg.annotations:
        n_annotated += apply_annotations(samples, load_annotations(str(path)))
    info["annotated_frames"] = n_annotated
    return samples, info


def run(cfg: RunConfig, log: Callable[[str], None] = print) -> Path:
    """Executes a full evaluation run.

    Args:
        cfg: Run configuration.
        log: Progress output.

    Returns:
        The run folder.

    Raises:
        RuntimeError: If no frames could be loaded.
    """
    out = Path(cfg.results_root) / cfg.run_name
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    device = dev.select_device(cfg.device)
    model_names = registry.resolve(cfg.models)
    log(f"Run {cfg.run_name}: device {device} ({dev.device_name(device)}), models {', '.join(model_names)}")

    samples, data_info = load_samples(cfg, log)
    if not samples:
        raise RuntimeError(f"No frames loaded: {data_info}")
    log(
        f"Loaded {len(samples)} frames: "
        + ", ".join(f"{k} {v['frames']}" for k, v in data_info.items() if isinstance(v, dict))
    )

    cache = PredictionCache(cfg.cache_root)
    statuses = predict_models(model_names, samples, cache, device, cfg.warmup, cfg.recompute, log)
    usable = {n: statuses[n]["info"]["kind"] for n in model_names if statuses[n]["status"] != "failed"}
    # Partially predicted models (failed midway) are scored on the frames they have.
    for n in model_names:
        if statuses[n]["status"] == "failed" and statuses[n]["n_predicted"] + statuses[n]["n_cached"] > 0:
            usable[n] = statuses[n]["info"]["kind"]

    log("Ground scaling ...")
    fits = scoring.ground_fits(usable, samples, cache, cfg.ground, cfg.corridor.camera_height_m)
    log("Scoring ...")
    records, binned = scoring.score_frames(usable, samples, cache, ALIGNMENTS, cfg.max_depth, ground=fits)
    summary = scoring.aggregate(records)
    by_tag = scoring.aggregate_by_tag(records)
    curves = scoring.distance_curves(binned)
    ground = scoring.ground_summary(fits, samples, records)
    metric_models = [n for n, k in usable.items() if k == "metric"]
    warnings = scoring.score_warnings(metric_models, samples, cache, ALERT_LOGICS, cfg.corridor, ground=fits)
    ds_names = sorted({s.tags.get("dataset", "?") for s in samples})
    infos = {n: statuses[n]["info"] for n in usable}
    perf = {n: statuses[n]["perf"] for n in usable}

    if cfg.figures and usable:
        _make_figures(cfg, summary, by_tag, curves, infos, perf, ds_names, fig_dir, log)
    export.write_csv(out / "metrics.csv", export.metric_rows(summary, perf, ground, warnings))
    failed = [n for n in model_names if statuses[n]["status"] == "failed"]
    if failed:
        log(f"Failed models (see above): {', '.join(failed)}")
    log(f"Numbers: {out / 'metrics.csv'}, figures in {fig_dir}")
    return out


def _make_figures(cfg, summary, by_tag, curves, infos, perf, ds_names, fig_dir, log) -> list[Path]:
    """Writes the performance figures (PNG and PDF).

    Returns:
        Path of every written figure without extension.
    """
    try:
        from blindspot.viz import plots
    except ImportError as e:
        log(f"Figures skipped (matplotlib missing: {e}); install with: uv sync --extra viz")
        return []
    fig_dir.mkdir(parents=True, exist_ok=True)
    highlight = [n.strip() for n in cfg.highlight.split(",") if n.strip()]
    figs: list[Path] = []
    for ds in ds_names:
        jobs = {
            "accuracy_vs_latency": lambda stem: plots.accuracy_vs_latency(summary, infos, perf, ds, stem),
            "raw_vs_scaled": lambda stem: plots.raw_vs_scaled(summary, infos, ds, stem),
            "near_range": lambda stem: plots.near_range(summary, infos, ds, stem),
            "error_over_distance": lambda stem: plots.error_over_distance(
                curves, infos, ds, highlight, stem, cfg.corridor.warn_range_m
            ),
            "conditions": lambda stem: plots.conditions(by_tag, infos, ds, stem),
        }
        for name, make in jobs.items():
            stem = fig_dir / f"{ds}_{name}"
            if make(stem):
                figs.append(stem)
    log(f"{len(figs)} figures (PNG and PDF) in {fig_dir}")
    return figs
