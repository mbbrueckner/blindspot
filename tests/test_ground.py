"""Ground scaling (WP 2.2): plane fit, disparity fit, fallback, gravity from ARKit and scoring."""

import math

import numpy as np
import pytest

from blindspot.alerts import ALERT_LOGICS, CorridorConfig
from blindspot.core import Intrinsics, Sample
from blindspot.data import sanpo, stray
from blindspot.eval import scoring
from blindspot.eval.cache import PredictionCache
from blindspot.models.base import disparity_to_pseudo_depth
from blindspot.scaling import GroundConfig, GroundScaler, apply_fit, fit_disparity, fit_scale

H, W = 120, 160
K = Intrinsics(100.0, 100.0, 80.0, 60.0)
HEIGHT = 1.3


def up_for_pitch(pitch_deg: float) -> tuple[float, float, float]:
    """Up vector of a camera tilted down by ``pitch_deg`` (camera coordinates: x right, y down, z forward)."""
    t = math.radians(pitch_deg)
    return (0.0, -math.cos(t), -math.sin(t))


def floor_depth(pitch_deg: float = 0.0, height: float = HEIGHT, far: float = 30.0) -> np.ndarray:
    """Depth of a flat floor ``height`` below the camera; pixels above the horizon see a wall at ``far``."""
    up = np.array(up_for_pitch(pitch_deg))
    u = (np.arange(W) - K.cx) / K.fx
    v = (np.arange(H) - K.cy) / K.fy
    rays = np.stack(np.broadcast_arrays(u[None, :], v[:, None], np.ones((H, W))), axis=-1)
    down = -(rays @ up)  # > 0 below the horizon
    with np.errstate(divide="ignore"):
        depth = np.where(down > 1e-6, height / down, far)
    return np.minimum(depth, far).astype(np.float32)


# ---- Metric models: plane fit ----


@pytest.mark.parametrize("pitch", [0.0, 8.0, -4.0])
def test_fit_scale_recovers_scale_and_pitch(pitch):
    gt = floor_depth(pitch)
    fit = fit_scale(gt * 0.7, K, HEIGHT, up=up_for_pitch(pitch))
    assert fit.ok and fit.source == "fit"
    assert fit.scale == pytest.approx(1 / 0.7, rel=1e-3)
    assert fit.camera_height_pred == pytest.approx(0.7 * HEIGHT, rel=1e-3)
    assert fit.pitch_deg == pytest.approx(pitch, abs=0.1)
    assert np.allclose(apply_fit(gt * 0.7, fit), gt, rtol=1e-3)


def test_fit_scale_without_gravity_assumes_level_but_fits_the_tilt():
    gt = floor_depth(10.0)
    fit = fit_scale(gt * 1.2, K, HEIGHT)  # no up vector: only bounds the normal (20 degrees)
    assert (
        fit.ok
        and fit.scale == pytest.approx(1 / 1.2, rel=1e-3)
        and fit.pitch_deg == pytest.approx(10, abs=0.1)
    )


def test_fit_scale_ignores_an_obstacle_on_the_floor():
    depth = floor_depth()
    depth[70:120, 60:100] = 1.5  # box straight ahead covering part of the floor
    fit = fit_scale(depth * 0.8, K, HEIGHT)
    assert fit.ok and fit.scale == pytest.approx(1 / 0.8, rel=1e-3)
    assert fit.inlier_frac < 0.95


def test_fit_scale_fails_on_a_wall_and_a_table():
    wall = np.full((H, W), 2.0, np.float32)
    fit = fit_scale(wall, K, HEIGHT)
    assert not fit.ok and fit.reason
    table = floor_depth(height=0.5)  # horizontal surface 0.5 m below the camera: scale 2.6, implausible
    fit = fit_scale(table, K, HEIGHT)
    assert not fit.ok and "scale" in fit.reason
    assert fit_scale(table, K, HEIGHT, GroundConfig(scale_range=(0.25, 4.0))).ok


def test_fit_scale_too_few_candidates():
    depth = np.full((H, W), np.nan, np.float32)
    fit = fit_scale(depth, K, HEIGHT)
    assert not fit.ok and "candidates" in fit.reason and math.isnan(fit.scale)
    assert np.isnan(apply_fit(depth, fit)).all()


# ---- Relative models: disparity fit with known normal ----


@pytest.mark.parametrize("pitch", [0.0, 6.0])
def test_fit_disparity_recovers_metric_depth(pitch):
    gt = floor_depth(pitch)
    gt[20:100, 70:90] = 2.0  # pole in front of the camera, also above the horizon
    pseudo = disparity_to_pseudo_depth(3.0 / gt + 0.4)  # affine disparity, as a relative model outputs
    fit = fit_disparity(pseudo, K, HEIGHT, up=up_for_pitch(pitch))
    assert fit.ok and fit.form == "disparity"
    assert np.allclose(apply_fit(pseudo, fit), gt, rtol=1e-3)


def test_fit_disparity_with_wrong_pitch_is_biased():
    gt = floor_depth(6.0)
    pseudo = disparity_to_pseudo_depth(3.0 / gt + 0.4)
    fit = fit_disparity(pseudo, K, HEIGHT)  # assumes a level camera: the horizon is misplaced
    err = np.nanmedian(np.abs(apply_fit(pseudo, fit) / gt - 1)[gt < 10])
    assert err > 0.05


# ---- Fallback ----


def test_scaler_metric_falls_back_to_raw():
    scaler = GroundScaler("metric")
    floor = floor_depth()
    depth, fit = scaler(floor * 0.8, K, HEIGHT)
    assert fit.source == "fit" and np.allclose(depth, floor, rtol=1e-3)
    wall = np.full((H, W), 3.0, np.float32)
    depth, fit = scaler(wall, K, HEIGHT)
    assert fit.source == "raw" and not fit.ok and fit.scale == 1.0 and np.array_equal(depth, wall)


def test_scaler_relative_reuses_the_previous_fit():
    scaler = GroundScaler("relative")
    wall = np.full((H, W), 1.0, np.float32)
    depth, fit = scaler(wall, K, HEIGHT)
    assert fit.source == "none" and np.isnan(depth).all()
    gt = floor_depth()
    pseudo = disparity_to_pseudo_depth(3.0 / gt + 0.4)
    _, good = scaler(pseudo, K, HEIGHT)
    assert good.source == "fit"
    _, fit = scaler(wall, K, HEIGHT)
    assert fit.source == "previous" and not fit.ok and fit.scale == good.scale and fit.reason
    scaler.reset()
    assert scaler(wall, K, HEIGHT)[1].source == "none"
    with pytest.raises(ValueError):
        GroundScaler("other")


# ---- Gravity from ARKit ----


def test_up_from_quaternion():
    # A level camera: OpenCV camera axes (y down, z forward) in a y-up world = 180 degrees about x.
    assert stray.up_from_quaternion(1, 0, 0, 0) == pytest.approx((0, -1, 0), abs=1e-9)
    # Tilted down by 10 degrees: rotate the level camera about its own x axis.
    t = math.radians(10) / 2
    q_level, q_tilt = np.array([1.0, 0, 0, 0]), np.array([-math.sin(t), 0, 0, math.cos(t)])
    x1, y1, z1, w1 = q_level
    x2, y2, z2, w2 = q_tilt
    q = (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )
    up = stray.up_from_quaternion(*q)
    assert math.degrees(math.asin(-up[2])) == pytest.approx(10, abs=1e-6)


def test_sanpo_loader_takes_up_from_camera_poses(tmp_path):
    from conftest import write_sanpo_session

    session = write_sanpo_session(tmp_path, n_frames=2)
    assert sanpo.load_sample(session, 0).up is None  # no camera_poses.csv: level camera assumed
    # SANPO world has y down: a level camera is the identity, a camera tilted down by 15 degrees is a
    # rotation about its x axis by -15 degrees.
    t = math.radians(-15) / 2
    lines = ["tracking_state,pos_x,pos_y,pos_z,q_x,q_y,q_z,q_w", "TrackingState.READY,0,0,0,0,0,0,1"]
    lines.append(f"TrackingState.READY,0,0,0,{math.sin(t)},0,0,{math.cos(t)}")
    (session / "camera_chest" / "camera_poses.csv").write_text("\n".join(lines) + "\n")
    assert sanpo.load_sample(session, 0).up == pytest.approx((0, -1, 0), abs=1e-9)
    up = sanpo.load_sample(session, 1).up
    assert math.degrees(math.asin(-up[2])) == pytest.approx(15, abs=1e-6)  # pitch, + = looking down


def test_stray_loader_attaches_up_vector(stray_recording):
    samples = stray.load_recording(stray_recording, stride=1)
    assert samples and all(s.up == pytest.approx((0, 1, 0)) for s in samples)  # identity poses


# ---- Scoring ----


def floor_samples(n=3, recording="rec"):
    out = []
    for i in range(n):
        gt = floor_depth(2.0 * i)
        tags = {"dataset": "iphone", "recording": recording}
        out.append(
            Sample(
                f"{recording}/{i:06d}",
                np.zeros((H, W, 3), np.uint8),
                gt,
                K,
                tags=tags,
                up=up_for_pitch(2.0 * i),
            )
        )
    return out


def test_scoring_with_ground_fits(tmp_path):
    samples = floor_samples()
    cache = PredictionCache(tmp_path)
    for s in samples:
        cache.save("metric", s.frame_id, s.depth * 0.7)
        cache.save("relative", s.frame_id, disparity_to_pseudo_depth(2.0 / s.depth + 0.3))
    models = {"metric": "metric", "relative": "relative"}
    fits = scoring.ground_fits(models, samples, cache, default_height_m=HEIGHT)
    assert len(fits) == 6 and all(f.ok for f in fits.values())
    records, _ = scoring.score_frames(models, samples, cache, ground=fits)
    ground = [r for r in records if r["alignment"] == "ground" and r["range"] == "all"]
    assert {r["model"] for r in ground} == {"metric", "relative"}
    assert all(r["delta1"] > 0.99 for r in ground)  # float16 cache, far floor pixels
    raw = [r for r in records if r["alignment"] == "raw" and r["model"] == "metric" and r["range"] == "all"]
    assert all(r["delta1"] < 0.01 for r in raw)
    summary = {g["model"]: g for g in scoring.ground_summary(fits, samples, records)}
    assert summary["metric"]["fit_rate"] == 1 and summary["metric"]["scale_error"] < 0.01
    assert summary["metric"]["pitch_error_deg"] < 0.5 and math.isnan(summary["relative"]["scale_error"])
    rows = scoring.score_warnings(["metric"], samples, cache, ALERT_LOGICS, CorridorConfig(), ground=fits)
    variants = {r["variant"] for r in rows}
    assert {"metric+ground+corridor", "relative+ground+corridor", "metric+corridor"} <= variants
    rate = {r["variant"]: r["alert_rate"] for r in rows}
    assert rate["metric+ground+corridor"] == rate["reference+corridor"]  # same alerts as the true depth


def test_ground_uses_the_measured_camera_height(tmp_path):
    s = floor_samples(1)[0]
    s.tags["camera_height_m"] = "1.5"
    cache = PredictionCache(tmp_path)
    cache.save("m", s.frame_id, s.depth)
    fit = scoring.ground_fits({"m": "metric"}, [s], cache, default_height_m=HEIGHT)[("m", s.frame_id)]
    assert fit.scale == pytest.approx(1.5 / HEIGHT, rel=1e-2)


def test_frames_without_depth_count_as_zero_delta1(tmp_path):
    samples = floor_samples(2)
    wall = np.full((H, W), 1.0, np.float32)  # no ground: no fit, so no depth for the first frame
    cache = PredictionCache(tmp_path)
    cache.save("rel", samples[0].frame_id, wall)
    cache.save("rel", samples[1].frame_id, disparity_to_pseudo_depth(2.0 / samples[1].depth + 0.3))
    models = {"rel": "relative"}
    fits = scoring.ground_fits(models, samples, cache, default_height_m=HEIGHT)
    assert fits[("rel", samples[0].frame_id)].source == "none"
    records, _ = scoring.score_frames(models, samples, cache, alignments=("ground",), ground=fits)
    (row,) = [r for r in scoring.aggregate(records) if r["range"] == "all"]
    assert row["n_frames"] == 2 and row["n_no_depth"] == 1
    assert row["delta1"] == pytest.approx(0.5, abs=0.01)  # the second frame is right, the first counts 0
    assert row["abs_rel"] < 0.01  # AbsRel only over frames with depth


def test_score_frames_without_fits_skips_ground(tmp_path):
    s = floor_samples(1)[0]
    cache = PredictionCache(tmp_path)
    cache.save("m", s.frame_id, s.depth)
    records, _ = scoring.score_frames({"m": "metric"}, [s], cache)
    assert "ground" not in {r["alignment"] for r in records}
