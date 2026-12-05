"""Computes all metrics from cached predictions, so they can be recomputed without running the models.

The central data structure is a list of *frame records*, one per (model, frame, alignment, depth
range), with the frame's tags. Aggregation is a mean over frames (as in
:func:`~blindspot.eval.runner.evaluate_variant`), skipping frames without valid reference pixels in that
range. A frame for which the system has no depth at all (a relative model before its first ground fit)
is not skipped: it counts with δ1 = 0 (no pixel is right), while AbsRel and RMSE are undefined for it;
``n_no_depth`` counts these frames.

Ground scaling (WP 2.2) is fitted once per model and frame by :func:`ground_fits` and then used both as
the ``ground`` alignment and for the alert variants "model + ground scaling".
"""

from collections import defaultdict
from dataclasses import replace
from typing import Callable, Optional, Sequence

import numpy as np

from blindspot.alerts.corridor import CorridorConfig
from blindspot.core import Sample
from blindspot.eval.alignment import ALIGNMENTS, align, clip_depth, resize_to
from blindspot.eval.cache import PredictionCache
from blindspot.eval.metrics import DEPTH_RANGES, binned_abs_rel, range_metrics, warning_metrics
from blindspot.scaling.ground import GroundConfig, GroundFit, GroundScaler, apply_fit

GroundFits = dict[tuple[str, str], GroundFit]  # (model, frame_id) -> fit

METRICS = ("abs_rel", "rmse", "delta1")
# Tags used for grouping; "obstacles" may hold several values joined with "-".
GROUP_TAGS = ("env", "scene", "light", "obstacles")
MULTI_VALUE_TAGS = ("obstacles",)


def alignments_for(kind: str, alignments: Sequence[str] = ALIGNMENTS) -> list[str]:
    """Alignment modes that make sense for a model kind ("raw" only for metric models)."""
    return [a for a in alignments if a != "raw" or kind == "metric"]


def primary_alignment(kind: str) -> str:
    """Alignment used for panels and headline numbers: raw for metric, affine for relative models.

    Relative models predict disparity up to scale *and shift*, so a single scale factor (median) cannot
    fit them; affine alignment in disparity is the standard protocol for them.
    """
    return "raw" if kind == "metric" else "affine"


def sequence_of(sample: Sample) -> str:
    """Sequence a frame belongs to (recording or SANPO session); ground-scaling fallbacks stay inside it."""
    tags = sample.tags
    return f"{tags.get('dataset', '?')}/{tags.get('recording') or tags.get('session') or '?'}"


def camera_height_of(sample: Sample, default_m: float) -> float:
    """Measured camera height of the frame's recording (manifest tag), otherwise ``default_m``."""
    height = sample.tags.get("camera_height_m")
    return float(height) if height else default_m


def ground_fits(
    models: dict[str, str],
    samples: Sequence[Sample],
    cache: PredictionCache,
    cfg: GroundConfig = GroundConfig(),
    default_height_m: float = 1.30,
) -> GroundFits:
    """Ground scaling of the cached predictions, frame by frame in sample order.

    One :class:`~blindspot.scaling.ground.GroundScaler` per model and sequence: a frame without ground
    keeps the raw prediction (metric models) or the last valid fit of the same recording (relative
    models). Uses the frame's up vector (ARKit, SANPO poses) where the sample has one, otherwise a level
    camera.

    Args:
        models: Model name -> kind ("metric" or "relative").
        samples: Test images in recording order; frames without a cached prediction are skipped.
        cache: Prediction cache.
        cfg: Fit parameters.
        default_height_m: Camera height for frames without a ``camera_height_m`` tag.

    Returns:
        Dict (model, frame_id) -> fit (``source`` tells whether it is the frame's own fit or a fallback).
    """
    fits: GroundFits = {}
    for name, kind in models.items():
        scalers: dict[str, GroundScaler] = {}
        for s in samples:
            if not cache.has(name, s.frame_id):
                continue
            scaler = scalers.setdefault(sequence_of(s), GroundScaler(kind, cfg))
            pred = resize_to(cache.load(name, s.frame_id), s.depth.shape)
            fits[(name, s.frame_id)] = scaler.fit(
                pred, s.intrinsics, camera_height_of(s, default_height_m), s.up
            )
    return fits


def score_frames(
    models: dict[str, str],
    samples: Sequence[Sample],
    cache: PredictionCache,
    alignments: Sequence[str] = ALIGNMENTS,
    max_depth: float = 10.0,
    bin_m: float = 0.5,
    ground: Optional[GroundFits] = None,
) -> tuple[list[dict], dict]:
    """Scores cached predictions of several models.

    Args:
        models: Model name -> kind ("metric" or "relative").
        samples: Test images; frames without a cached prediction are skipped.
        cache: Prediction cache.
        alignments: Alignment modes to evaluate.
        max_depth: Largest reference depth in meters, also used for alignment fits.
        bin_m: Bin width of the error-over-distance curve.
        ground: Fits from :func:`ground_fits`; without them the ``ground`` alignment is skipped. Frames
            whose fit gives no depth (relative model, no valid fit yet) get ``no_depth`` and δ1 = 0 in
            every range with reference pixels.

    Returns:
        (frame records, binned) where ``binned[(model, dataset, alignment)] = (sums, counts)`` of the
        per-pixel AbsRel per depth bin, pooled over frames.
    """
    records: list[dict] = []
    binned: dict[tuple, list[np.ndarray]] = {}
    for name, kind in models.items():
        for s in samples:
            if not cache.has(name, s.frame_id):
                continue
            pred = resize_to(cache.load(name, s.frame_id), s.depth.shape)
            dataset = s.tags.get("dataset", "?")
            for mode in alignments_for(kind, alignments):
                if mode == "ground":
                    gfit = (ground or {}).get((name, s.frame_id))
                    if gfit is None:
                        continue
                    aligned, fit = apply_fit(pred, gfit), {"scale": gfit.scale, "shift": gfit.shift}
                else:
                    aligned, fit = align(pred, s.depth, mode, max_depth)
                aligned = clip_depth(aligned, max_depth)
                metrics = range_metrics(aligned, s.depth)
                if not np.isfinite(aligned).any():
                    _mark_no_depth(metrics, s.depth)
                for rng, m in metrics.items():
                    records.append(
                        {
                            "model": name,
                            "dataset": dataset,
                            "frame_id": s.frame_id,
                            "alignment": mode,
                            "range": rng,
                            **m,
                            "scale": fit["scale"],
                            "tags": s.tags,
                        }
                    )
                sums, counts = binned_abs_rel(aligned, s.depth, bin_m, max_depth)
                key = (name, dataset, mode)
                if key in binned:
                    binned[key][0] += sums
                    binned[key][1] += counts
                else:
                    binned[key] = [sums, counts]
    return records, {k: (v[0], v[1]) for k, v in binned.items()}


def _mark_no_depth(metrics: dict[str, dict], gt: np.ndarray) -> None:
    """Marks the ranges of a frame without any predicted depth that have reference pixels (δ1 = 0)."""
    reference = range_metrics(np.ones_like(gt), gt)
    for rng, m in metrics.items():
        if reference[rng]["n_pixels"] > 0:
            m |= {"delta1": 0.0, "no_depth": True}


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def aggregate(
    records: Sequence[dict], keys: Sequence[str] = ("model", "dataset", "alignment", "range")
) -> list[dict]:
    """Means over frames, grouped by the given record keys.

    Args:
        records: Frame records from :func:`score_frames`.
        keys: Record keys to group by.

    Returns:
        One dict per group with the key values, the mean of each metric over the counted frames,
        ``n_frames`` (counted frames: valid pixels, or no depth at all, see the module description),
        ``n_no_depth`` (frames without depth, in δ1 with 0, not in AbsRel and RMSE) and ``n_pixels`` (sum).
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in groups.items():
        valid = [r for r in rs if r["n_pixels"] > 0]
        missing = [r for r in rs if r.get("no_depth")]
        row = dict(zip(keys, key))
        row |= {m: _mean([r[m] for r in valid]) for m in ("abs_rel", "rmse")}
        row["delta1"] = _mean([r["delta1"] for r in valid + missing])
        row |= {
            "n_frames": len(valid) + len(missing),
            "n_no_depth": len(missing),
            "n_pixels": int(sum(r["n_pixels"] for r in rs)),
        }
        out.append(row)
    return out


def tag_values(tags: dict, tag: str) -> list[str]:
    """Values of one tag of a frame (several for multi-value tags such as obstacles)."""
    value = tags.get(tag)
    if value is None:
        return []
    return value.split("-") if tag in MULTI_VALUE_TAGS else [value]


def aggregate_by_tag(
    records: Sequence[dict], tags: Sequence[str] = GROUP_TAGS, range_name: str = "all"
) -> list[dict]:
    """Means over frames per model, dataset, alignment, tag and tag value.

    A frame with several obstacle types counts once for each type.

    Args:
        records: Frame records from :func:`score_frames`.
        tags: Tag names to group by.
        range_name: Depth range to use.

    Returns:
        Rows with ``model``, ``dataset``, ``alignment``, ``tag``, ``value``, the metric means and
        ``n_frames``.
    """
    expanded = []
    for r in records:
        if r["range"] != range_name:
            continue
        for tag in tags:
            for value in tag_values(r["tags"], tag):
                expanded.append({**r, "tag": tag, "value": value})
    return aggregate(expanded, ("model", "dataset", "alignment", "tag", "value"))


def distance_curves(binned: dict, bin_m: float = 0.5, min_pixels: int = 100) -> list[dict]:
    """Error-over-distance curves from pooled bins.

    Args:
        binned: Output of :func:`score_frames`.
        bin_m: Bin width in meters.
        min_pixels: Bins with fewer pixels are NaN (too few to be meaningful).

    Returns:
        One dict per (model, dataset, alignment) with ``bin_centers_m``, ``abs_rel`` and ``n_pixels`` lists.
    """
    out = []
    for (model, dataset, mode), (sums, counts) in binned.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(counts >= min_pixels, sums / np.maximum(counts, 1), np.nan)
        out.append(
            {
                "model": model,
                "dataset": dataset,
                "alignment": mode,
                "bin_centers_m": ((np.arange(len(sums)) + 0.5) * bin_m).tolist(),
                "abs_rel": mean.tolist(),
                "n_pixels": counts.astype(int).tolist(),
            }
        )
    return out


def score_warnings(
    models: Sequence[str],
    samples: Sequence[Sample],
    cache: PredictionCache,
    logics: dict[str, Callable],
    cfg: CorridorConfig,
    include_reference: bool = True,
    ground: Optional[GroundFits] = None,
) -> list[dict]:
    """Warning metrics of variants "model + alert logic", from cached raw or ground-scaled predictions.

    Also reports the alert rate (share of frames with at least one alert), which is meaningful even
    without obstacle annotation. With ``include_reference`` the alert logics also run on the reference
    depth ("reference" pseudo-model): an oracle that measures the alert logic alone.

    Args:
        models: Metric model names.
        samples: Test images; recall etc. need ``Sample.obstacles``.
        cache: Prediction cache.
        logics: Name -> alert function ``fn(depth, intrinsics, cfg)``.
        cfg: Corridor parameters (``warn_range_m`` is also the evaluation range); the camera height is
            taken per frame from the ``camera_height_m`` tag (manifest) where available.
        include_reference: Add the oracle rows.
        ground: Fits from :func:`ground_fits`; adds the variants "model+ground+logic" for every model
            in it (relative models too, ground scaling makes them metric).

    Returns:
        Rows with ``variant``, ``model``, ``logic``, ``dataset``, ``alert_rate``, ``n_frames``,
        ``n_annotated`` and the metrics of :func:`~blindspot.eval.metrics.warning_metrics`.
    """
    rows = []
    by_dataset: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_dataset[s.tags.get("dataset", "?")].append(s)
    ground = ground or {}
    # (variant prefix, cache name or None for the reference depth, apply ground scaling)
    sources: list[tuple[str, Optional[str], bool]] = [(m, m, False) for m in models]
    sources += [(f"{m}+ground", m, True) for m in dict.fromkeys(m for m, _ in ground)]
    if include_reference:
        sources.append(("reference", None, False))
    for model, cache_name, scaled in sources:
        for dataset, ds in by_dataset.items():
            usable = [
                s
                for s in ds
                if cache_name is None
                or (cache.has(cache_name, s.frame_id) and (not scaled or (cache_name, s.frame_id) in ground))
            ]
            if not usable:
                continue
            depths = []
            for s in usable:
                if cache_name is None:
                    depths.append(s.depth)
                    continue
                pred = resize_to(cache.load(cache_name, s.frame_id), s.depth.shape)
                depths.append(apply_fit(pred, ground[(cache_name, s.frame_id)]) if scaled else pred)
            cfgs = [_corridor_for(s, cfg) for s in usable]
            for logic, fn in logics.items():
                alerts = [fn(d, s.intrinsics, c) for d, s, c in zip(depths, usable, cfgs)]
                rows.append(
                    {
                        "variant": f"{model}+{logic}",
                        "model": model,
                        "logic": logic,
                        "dataset": dataset,
                        "alert_rate": float(np.mean([bool(a) for a in alerts])),
                        "n_frames": len(usable),
                        "n_annotated": sum(s.obstacles is not None for s in usable),
                        **warning_metrics(usable, alerts, cfg.warn_range_m),
                    }
                )
    return rows


def ground_summary(fits: GroundFits, samples: Sequence[Sample], records: Sequence[dict]) -> list[dict]:
    """How well ground scaling worked, per model and dataset.

    Args:
        fits: Output of :func:`ground_fits`.
        samples: Test images (for the dataset tag and the measured up vector).
        records: Frame records from :func:`score_frames` (for the oracle median scale).

    Returns:
        Rows with ``model``, ``dataset``, ``n_frames``, ``fit_rate`` (share of frames with their own
        valid fit), the share per fallback ``source`` (``from_previous``, ``raw``, ``none``), the median
        ``inlier_frac`` of the valid fits, ``pitch_error_deg`` (median |pitch of the fitted plane - pitch
        from the up vector|, metric models on frames with a measured up vector) and, for metric models,
        ``scale_error`` (median |s_ground / s_oracle - 1| over the frames with their own valid fit, oracle
        = median alignment) and ``within_10pct`` (share of those frames with an error below 10 %).
    """
    by_id = {s.frame_id: s for s in samples}
    oracle = {
        (r["model"], r["frame_id"]): r["scale"]
        for r in records
        if r["alignment"] == "median" and r["range"] == "all"
    }
    groups: dict[tuple[str, str], list[tuple[Sample, GroundFit]]] = defaultdict(list)
    for (model, frame_id), fit in fits.items():
        s = by_id[frame_id]
        groups[(model, s.tags.get("dataset", "?"))].append((s, fit))
    rows = []
    for (model, dataset), items in groups.items():
        n = len(items)
        own = [(s, f) for s, f in items if f.ok]
        pitch_err, scale_err = [], []
        for s, f in own:
            if f.form != "scale":
                continue
            if s.up is not None:
                pitch_err.append(abs(f.pitch_deg - np.degrees(np.arcsin(-np.clip(s.up[2], -1, 1)))))
            ref = oracle.get((model, s.frame_id))
            if ref is not None and np.isfinite(ref) and ref > 0:
                scale_err.append(abs(f.scale / ref - 1))
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "n_frames": n,
                "fit_rate": len(own) / n,
                "from_previous": sum(f.source == "previous" for _, f in items) / n,
                "raw": sum(f.source == "raw" for _, f in items) / n,
                "none": sum(f.source == "none" for _, f in items) / n,
                "inlier_frac": float(np.median([f.inlier_frac for _, f in own])) if own else float("nan"),
                "pitch_error_deg": float(np.median(pitch_err)) if pitch_err else float("nan"),
                "scale_error": float(np.median(scale_err)) if scale_err else float("nan"),
                "within_10pct": float(np.mean(np.array(scale_err) < 0.1)) if scale_err else float("nan"),
            }
        )
    return rows


def _corridor_for(sample: Sample, cfg: CorridorConfig) -> CorridorConfig:
    """Corridor configuration with the recording's measured camera height (manifest), if known."""
    height = sample.tags.get("camera_height_m")
    return replace(cfg, camera_height_m=float(height)) if height else cfg


__all__ = [
    "DEPTH_RANGES",
    "aggregate",
    "aggregate_by_tag",
    "alignments_for",
    "camera_height_of",
    "distance_curves",
    "ground_fits",
    "ground_summary",
    "primary_alignment",
    "score_frames",
    "score_warnings",
    "sequence_of",
]
