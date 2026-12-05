"""Runner, scoring, CSV export and the whole pipeline with dummy models (no torch, no weights)."""

import csv
import json
import pathlib

import numpy as np
import pytest
from conftest import write_sanpo_session, write_stray_recording

from blindspot.core import Intrinsics, Sample
from blindspot.eval import export, scoring
from blindspot.eval.cache import PredictionCache
from blindspot.eval.pipeline import load_samples, make_config, run
from blindspot.eval.runner import predict_models
from blindspot.models import registry
from blindspot.models.base import ModelInfo

DUMMIES = {
    "dummy_perfect": ("metric", "tests.dummy_models:ScaledDepth", {"factor": 1.0}),
    "dummy_far": ("metric", "tests.dummy_models:ScaledDepth", {"factor": 2.0}),
    "dummy_rel": ("relative", "tests.dummy_models:RelativeDisparity", {}),
    "dummy_broken": ("metric", "tests.dummy_models:BrokenLoad", {}),
    "dummy_shape": ("metric", "tests.dummy_models:WrongShape", {}),
    "dummy_missing": ("metric", "tests.no_such_module:Model", {}),
}


@pytest.fixture(autouse=True)
def dummy_registry():
    for name, (kind, target, kwargs) in DUMMIES.items():
        family = "Dummy rel" if kind == "relative" else "Dummy"
        registry.register(ModelInfo(name, name, family, kind, False, "test"), target, **kwargs)
    yield
    for name in DUMMIES:
        registry.unregister(name)


def make_samples(n=3, h=12, w=16):
    """Samples whose red channel encodes the reference depth (red = 20 * depth), see dummy_models."""
    out = []
    for i in range(n):
        depth = np.tile(np.linspace(1.0, 8.0, w, dtype=np.float32), (h, 1)) + 0.2 * i
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[:, :, 0] = np.round(depth * 20).astype(np.uint8)
        depth = rgb[:, :, 0].astype(np.float32) / 20  # exactly representable
        tags = {"dataset": "iphone", "env": "out", "obstacles": "pole-bike" if i else "none"}
        out.append(Sample(f"rec/{i:06d}", rgb, depth, Intrinsics(20, 20, w / 2, h / 2), tags=tags))
    return out


def read_metrics(out: pathlib.Path) -> dict[tuple, str]:
    """metrics.csv as (dataset, model, variant, range, metric) -> value."""
    with open(out / "metrics.csv", newline="") as f:
        return {tuple(r[c] for c in export.COLUMNS[:-1]): r["value"] for r in csv.DictReader(f)}


def test_predict_models_caches_and_reports_failures(tmp_path):
    samples = make_samples()
    cache = PredictionCache(tmp_path)
    names = ["dummy_perfect", "dummy_broken", "dummy_shape", "dummy_missing", "dummy_rel"]
    status = predict_models(names, samples, cache, "cpu", warmup=1, log=lambda m: None)
    assert status["dummy_perfect"]["status"] == "ok" and status["dummy_perfect"]["n_predicted"] == 3
    assert status["dummy_broken"]["status"] == "failed" and status["dummy_broken"]["stage"] == "load"
    assert "weights not found" in status["dummy_broken"]["error"]
    assert status["dummy_shape"]["stage"] == "predict" and "shape" in status["dummy_shape"]["error"]
    assert status["dummy_missing"]["stage"] == "import"
    perf = status["dummy_perfect"]["perf"]
    assert perf["n_timed"] == 3 and perf["mean_ms"] >= 0 and perf["device"] == "cpu"
    assert cache.read_json("dummy_perfect", "perf_cpu")["n_timed"] == 3
    again = predict_models(["dummy_perfect"], samples, cache, "cpu", log=lambda m: None)
    assert again["dummy_perfect"]["status"] == "cached" and again["dummy_perfect"]["perf"]["n_timed"] == 3


def test_scoring_alignment_ranges_tags_and_warnings(tmp_path):
    samples = make_samples()
    cache = PredictionCache(tmp_path)
    predict_models(
        ["dummy_perfect", "dummy_far", "dummy_rel"], samples, cache, "cpu", warmup=0, log=lambda m: None
    )
    models = {"dummy_perfect": "metric", "dummy_far": "metric", "dummy_rel": "relative"}
    records, binned = scoring.score_frames(models, samples, cache)
    summary = {(r["model"], r["alignment"], r["range"]): r for r in scoring.aggregate(records)}
    assert summary[("dummy_perfect", "raw", "all")]["abs_rel"] == pytest.approx(0, abs=1e-3)
    assert summary[("dummy_far", "raw", "2-5")]["abs_rel"] == pytest.approx(
        1.0, abs=1e-2
    )  # 2x, below the clip
    assert summary[("dummy_far", "raw", "all")]["abs_rel"] < 1.0  # predictions above 10 m are clipped
    assert summary[("dummy_far", "median", "all")]["abs_rel"] == pytest.approx(0, abs=1e-2)
    assert summary[("dummy_rel", "affine", "0-2")]["abs_rel"] == pytest.approx(0, abs=1e-2)
    assert ("dummy_rel", "raw", "all") not in summary  # raw only for metric models
    by_tag = scoring.aggregate_by_tag(records)
    obstacles = {
        r["value"]: r["n_frames"]
        for r in by_tag
        if r["model"] == "dummy_far" and r["alignment"] == "raw" and r["tag"] == "obstacles"
    }
    assert obstacles == {"none": 1, "pole": 2, "bike": 2}  # multi-value tag counted per value
    curves = scoring.distance_curves(binned, min_pixels=1)
    far = next(c for c in curves if c["model"] == "dummy_far" and c["alignment"] == "raw")
    assert np.nanmax(far["abs_rel"]) == pytest.approx(1.0, abs=1e-2)
    from blindspot.alerts import ALERT_LOGICS, CorridorConfig

    rows = scoring.score_warnings(["dummy_perfect"], samples, cache, ALERT_LOGICS, CorridorConfig())
    assert {r["variant"] for r in rows} == {
        "dummy_perfect+corridor",
        "dummy_perfect+naive",
        "reference+corridor",
        "reference+naive",
    }
    assert all(0 <= r["alert_rate"] <= 1 and r["n_annotated"] == 0 for r in rows)


def test_export_writes_long_csv(tmp_path):
    summary = [
        {
            "model": "m",
            "dataset": "iphone",
            "alignment": "ground",
            "range": "all",
            "abs_rel": 0.1,
            "rmse": 0.2,
        }
        | {"delta1": float("nan"), "n_frames": 3}
    ]
    perf = {"m": {"n_params": 2_500_000, "mean_ms": 12.5, "p95_ms": 14.0, "fps": 80.0}, "x": None}
    alerts = [
        {"model": "m", "scaling": "ground", "logic": "corridor", "dataset": "iphone", "alert_rate": 0.5},
        {"model": "reference", "scaling": "raw", "logic": "naive", "dataset": "iphone", "recall": 1.0},
    ]
    export.write_csv(tmp_path / "metrics.csv", export.metric_rows(summary, perf, alerts=alerts))
    m = read_metrics(tmp_path)
    assert m[("iphone", "m", "ground", "all", "abs_rel")] == "0.1"
    assert m[("iphone", "m", "ground", "all", "delta1")] == ""  # NaN
    assert m[("", "m", "", "", "params_m")] == "2.5" and m[("", "m", "", "", "load_s")] == ""
    assert m[("iphone", "m", "ground+corridor", "", "alert_rate")] == "0.5"
    assert m[("iphone", "reference", "naive", "", "recall")] == "1"
    assert not any(k[1] == "x" for k in m)


def test_pipeline_end_to_end(tmp_path):
    write_sanpo_session(tmp_path / "sanpo", "s1", n_frames=3)
    write_stray_recording(tmp_path / "iphone", "in_corridor_artificial_glass-person_01", n_depth=4)
    write_stray_recording(tmp_path / "iphone", "not_valid", n_depth=2)
    annotations = tmp_path / "ann.json"
    annotations.write_text(json.dumps({"in_corridor_artificial_glass-person_01/000001": []}))
    cfg = make_config(
        "smoke",
        run_name="t",
        models="dummy_perfect,dummy_rel,dummy_broken",
        sanpo_root=tmp_path / "sanpo",
        iphone_root=tmp_path / "iphone",
        iphone_split=None,
        iphone_stride=1,
        iphone_scale=1,
        annotations=[annotations],
        results_root=tmp_path / "results",
        cache_root=tmp_path / "results" / "cache",
        warmup=0,
        figures=False,
    )
    _, info = load_samples(cfg, log=lambda m: None)
    assert info["sanpo"]["frames"] == 3 and info["iphone"]["frames"] == 3
    assert info["iphone"]["skipped_invalid_names"] == ["not_valid"]
    assert info["annotated_frames"] == 1
    logs = []
    out = run(cfg, log=logs.append)
    assert any("Failed models" in line and "dummy_broken" in line for line in logs)
    m = read_metrics(out)
    assert {k[0] for k in m} == {"sanpo", "iphone", ""}
    assert not any(k[1] == "dummy_broken" for k in m)
    assert float(m[("iphone", "dummy_perfect", "raw", "all", "abs_rel")]) >= 0
    assert ("iphone", "dummy_rel", "ground", "all", "delta1") in m  # ground scaling for relative models too
    assert ("iphone", "dummy_perfect", "ground", "", "fit_rate") in m
    assert sorted(p.name for p in out.iterdir()) == ["metrics.csv"]  # figures off, no report


def test_pipeline_figures(tmp_path):
    pytest.importorskip("matplotlib")
    write_stray_recording(tmp_path / "iphone", "out_street_night_car_02", n_depth=4)
    write_stray_recording(tmp_path / "iphone", "in_room_day_none_01", n_depth=4)
    cfg = make_config(
        "smoke",
        run_name="f",
        models="dummy_perfect,dummy_far,dummy_rel",
        datasets=("iphone",),
        iphone_root=tmp_path / "iphone",
        iphone_split=None,
        iphone_recordings=["out_street_night_car_02", "in_room_day_none_01"],
        iphone_stride=1,
        iphone_scale=1,
        highlight="dummy_perfect,dummy_rel,not_a_model",
        results_root=tmp_path / "results",
        cache_root=tmp_path / "results" / "cache",
        warmup=0,
    )
    out = run(cfg, log=lambda m: None)
    names = {p.name for p in (out / "figures").iterdir()}
    for stem in ("accuracy_vs_latency", "raw_vs_scaled", "near_range", "error_over_distance", "conditions"):
        assert {f"iphone_{stem}.png", f"iphone_{stem}.pdf"} <= names, stem
    assert sorted(p.name for p in out.iterdir()) == ["figures", "metrics.csv"]


def test_pipeline_constant_baseline_with_sanpo_split_and_annotations(tmp_path):
    for sid in ("s1", "s2"):
        write_sanpo_session(tmp_path / "sanpo", sid, depth_value=2.5)
    split = tmp_path / "test.txt"
    split.write_text("s2\n")  # s1 is downloaded but not in the split
    ann = tmp_path / "ann.json"
    wall = {"box": [1, 1, 7, 5], "label": "wall", "in_path": True}  # 2.5 m, inside the 5 m range
    ann.write_text(json.dumps({"s2/camera_chest/000000": [wall]}))
    kwargs = dict(
        run_name="c",
        models="baseline",
        datasets=("sanpo",),
        sanpo_root=tmp_path / "sanpo",
        sanpo_split=split,
        annotations=[ann],
        results_root=tmp_path / "results",
        cache_root=tmp_path / "results" / "cache",
        warmup=0,
        figures=False,
    )
    _, info = load_samples(make_config("smoke", **kwargs), log=lambda m: None)
    assert info["sanpo"]["sessions"] == ["s2"] and info["annotated_frames"] == 1
    m = read_metrics(run(make_config("smoke", **kwargs), log=lambda m: None))
    abs_rel = float(m[("sanpo", "constant", "raw", "2-5", "abs_rel")])  # frames are 2.5 m and 3.5 m deep
    assert abs_rel == pytest.approx((3.5 / 2.5 + 2.5 / 3.5) / 2, rel=1e-5)
    for logic in ("corridor", "naive"):  # never alerts
        assert m[("sanpo", "constant", f"raw+{logic}", "", "n_positive")] == "1"
        assert m[("sanpo", "constant", f"raw+{logic}", "", "recall")] == "0"

    wall["box"] = [1, 1, 9, 5]  # wider than the 8 px image
    ann.write_text(json.dumps({"s2/camera_chest/000000": [wall]}))
    with pytest.raises(ValueError, match="outside"):
        run(make_config("smoke", **{**kwargs, "run_name": "bad"}), log=lambda m: None)


def test_full_preset_uses_the_versioned_sanpo_split_and_annotation():
    from blindspot.data.annotations import load_annotations
    from blindspot.data.sanpo import read_session_ids
    from blindspot.eval.pipeline import SANPO_TEST_ANNOTATIONS, SANPO_TEST_SPLIT

    cfg = make_config("full", run_name="x")
    assert cfg.sanpo_split == SANPO_TEST_SPLIT and cfg.annotations == [SANPO_TEST_ANNOTATIONS]
    root = pathlib.Path(__file__).resolve().parent.parent
    sessions = set(read_session_ids(root / SANPO_TEST_SPLIT))
    annotated = load_annotations(str(root / SANPO_TEST_ANNOTATIONS))
    assert annotated and {fid.split("/")[0] for fid in annotated} <= sessions
