"""Writes all numbers of a run to one CSV file in long format (one value per row).

Columns: ``dataset``, ``model``, ``variant``, ``range``, ``metric``, ``value``. One table holds every kind
of number, so it can be filtered or pivoted in a spreadsheet and quoted exactly in texts:

* depth error: ``variant`` = alignment (raw, ground, median, affine), ``range`` = depth range, metrics
  ``abs_rel``, ``rmse``, ``delta1``, ``n_frames``, ``n_no_depth`` (frames without any depth, counted in
  δ1 with 0, see :mod:`blindspot.eval.scoring`);
* performance: ``variant`` and ``range`` empty, ``dataset`` empty (measured once per model), metrics
  ``params_m``, ``load_s``, ``latency_ms``, ``latency_p95_ms``, ``fps``, ``peak_mem_mb``;
* ground scaling: ``variant`` = "ground", metrics from :func:`blindspot.eval.scoring.ground_summary`;
* alerts: ``variant`` = "<scaling>+<logic>" (e.g. "ground+corridor"; model "reference" runs the alert logic
  on the true depth), metrics from :func:`blindspot.eval.scoring.score_warnings`.

Missing values (NaN, None) are written as empty cells.
"""

import csv
import math
from pathlib import Path
from typing import Optional, Sequence

COLUMNS = ("dataset", "model", "variant", "range", "metric", "value")
DEPTH_METRICS = ("abs_rel", "rmse", "delta1", "n_frames", "n_no_depth")
PERF_METRICS = {
    "params_m": lambda p: p["n_params"] / 1e6 if p.get("n_params") else None,
    "load_s": lambda p: p.get("load_s"),
    "latency_ms": lambda p: p.get("mean_ms"),
    "latency_p95_ms": lambda p: p.get("p95_ms"),
    "fps": lambda p: p.get("fps"),
    "peak_mem_mb": lambda p: p.get("peak_mem_mb"),
}
GROUND_METRICS = (
    "fit_rate",
    "from_previous",
    "raw",
    "none",
    "inlier_frac",
    "pitch_error_deg",
    "scale_error",
    "within_10pct",
)
ALERT_METRICS = (
    "alert_rate",
    "recall",
    "false_alarm_rate",
    "direction_accuracy",
    "distance_mae_m",
    "n_positive",
    "n_negative",
)


def _row(*values) -> dict:
    return dict(zip(COLUMNS, values))


def metric_rows(
    summary: Sequence[dict],
    perf: dict[str, Optional[dict]],
    ground: Sequence[dict] = (),
    alerts: Sequence[dict] = (),
) -> list[dict]:
    """All numbers of a run as long-format rows (see module description).

    Args:
        summary: Aggregated depth metrics from :func:`blindspot.eval.scoring.aggregate`.
        perf: Model name -> performance dict from the prediction run (``None`` if unknown).
        ground: Rows from :func:`blindspot.eval.scoring.ground_summary`.
        alerts: Rows from :func:`blindspot.eval.scoring.score_warnings`.

    Returns:
        Rows with the keys of :data:`COLUMNS`.
    """
    rows = []
    for r in summary:
        key = (r["dataset"], r["model"], r["alignment"], r["range"])
        rows += [_row(*key, m, r.get(m)) for m in DEPTH_METRICS]
    for model, p in perf.items():
        if p:
            rows += [_row("", model, "", "", m, fn(p)) for m, fn in PERF_METRICS.items()]
    for g in ground:
        rows += [_row(g["dataset"], g["model"], "ground", "", m, g[m]) for m in GROUND_METRICS]
    for a in alerts:
        variant = f"{a['scaling']}+{a['logic']}" if a["model"] != "reference" else a["logic"]
        rows += [_row(a["dataset"], a["model"], variant, "", m, a.get(m)) for m in ALERT_METRICS]
    return rows


def _cell(value) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    """Writes long-format rows to a CSV file (comma-separated, header line, empty cell = missing).

    Args:
        path: Target file.
        rows: Rows with the keys of :data:`COLUMNS`.
    """
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow([_cell(r[c]) for c in COLUMNS])
