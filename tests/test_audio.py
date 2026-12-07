"""Stereo beeps (WP 3.2): mapping, panning and the block-wise synthesizer, without a sound card."""

import math

import numpy as np
import pytest

from blindspot.audio import (
    AudioConfig,
    BeepSynth,
    beep,
    beep_interval,
    pan_gains,
    render_alerts,
    select_alert,
)
from blindspot.core import Alert

CFG = AudioConfig()


def onsets(audio: np.ndarray, min_gap: int = 50) -> int:
    """Number of beeps: runs of non-silent samples separated by at least ``min_gap`` silent ones."""
    loud = np.flatnonzero(np.abs(audio).max(axis=1) > 0)
    if loud.size == 0:
        return 0
    return 1 + int(np.sum(np.diff(loud) > min_gap))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


# --- distance mapping -----------------------------------------------------------------------------


def test_interval_endpoints_and_clamping():
    assert beep_interval(CFG.near_m) == pytest.approx(CFG.min_interval_s)
    assert beep_interval(CFG.far_m) == pytest.approx(CFG.max_interval_s)
    assert beep_interval(0.1) == pytest.approx(CFG.min_interval_s)
    assert beep_interval(20.0) == pytest.approx(CFG.max_interval_s)


def test_interval_gets_shorter_when_closer():
    d = np.linspace(5.0, 0.5, 10)
    intervals = [beep_interval(x) for x in d]
    assert all(a > b for a, b in zip(intervals, intervals[1:]))


def test_continuous_below_threshold():
    cfg = AudioConfig(continuous_m=0.8)
    assert beep_interval(0.6, cfg) == pytest.approx(cfg.beep_s)
    assert beep_interval(1.0, cfg) > cfg.beep_s


# --- panning --------------------------------------------------------------------------------------


def test_pan_sides_and_constant_power():
    left, right, center = pan_gains("left"), pan_gains("right"), pan_gains("center")
    assert left == pytest.approx((1.0, 0.0), abs=1e-9)
    assert right == pytest.approx((0.0, 1.0), abs=1e-9)
    assert center[0] == pytest.approx(center[1]) == pytest.approx(1 / math.sqrt(2))
    for g in (left, right, center, pan_gains("left", AudioConfig(pan_strength=0.5))):
        assert g[0] ** 2 + g[1] ** 2 == pytest.approx(1.0)


def test_pan_strength_keeps_other_ear():
    left, right = pan_gains("left", AudioConfig(pan_strength=0.5))
    assert left > right > 0


def test_pan_unknown_direction():
    with pytest.raises(ValueError):
        pan_gains("up")


# --- alert selection ------------------------------------------------------------------------------


def test_select_nearest_from_unsorted():
    alerts = [Alert("left", 3.0), Alert("right", 1.2), Alert("center", 2.0)]
    assert select_alert(alerts) == Alert("right", 1.2)
    assert select_alert([]) is None


# --- beep and synthesizer -------------------------------------------------------------------------


def test_beep_shape_and_peak():
    b = beep()
    assert b.dtype == np.float32
    assert len(b) == round(CFG.beep_s * CFG.sample_rate)
    assert np.abs(b).max() <= CFG.volume + 1e-6
    assert b[0] == 0.0 and abs(b[-1]) < 0.01  # faded in and out


def test_silence_without_alert():
    synth = BeepSynth()
    assert not synth.render(CFG.sample_rate).any()


def test_left_alert_is_louder_left():
    synth = BeepSynth()
    synth.set_alert(Alert("left", 2.0))
    out = synth.render(CFG.sample_rate)
    assert out.dtype == np.float32 and out.shape == (CFG.sample_rate, 2)
    assert rms(out[:, 0]) > 0 and rms(out[:, 1]) == 0
    assert np.abs(out).max() <= CFG.volume + 1e-6


def test_center_alert_is_balanced():
    synth = BeepSynth()
    synth.set_alert(Alert("center", 2.0))
    out = synth.render(CFG.sample_rate)
    assert rms(out[:, 0]) == pytest.approx(rms(out[:, 1]))


@pytest.mark.parametrize("distance", [0.5, 1.5, 3.0, 5.0])
def test_beep_rate_matches_interval(distance):
    seconds = 4
    synth = BeepSynth()
    synth.set_alert(Alert("center", distance))
    out = synth.render(seconds * CFG.sample_rate)
    interval = round(beep_interval(distance) * CFG.sample_rate)
    assert onsets(out) == math.ceil(seconds * CFG.sample_rate / interval)


def test_closer_beeps_faster():
    counts = []
    for d in (4.0, 2.0, 0.8):
        synth = BeepSynth()
        synth.set_alert(Alert("center", d))
        counts.append(onsets(synth.render(3 * CFG.sample_rate)))
    assert counts[0] < counts[1] < counts[2]


def test_block_size_does_not_change_output():
    def run(block: int) -> np.ndarray:
        synth = BeepSynth()
        parts = []
        for step in range(40):  # alert changes every 0.05 s, as from a 20 fps loop
            direction = ("left", "center", "right")[step % 3]
            synth.set_alert(None if step % 13 == 12 else Alert(direction, 0.5 + step / 10))
            n = round(0.05 * CFG.sample_rate)
            while n > 0:
                m = min(block, n)
                parts.append(synth.render(m))
                n -= m
        return np.concatenate(parts)

    np.testing.assert_array_equal(run(64), run(10_000))
    np.testing.assert_array_equal(run(1), run(512))


def test_beep_finishes_on_its_side_after_alert_ends():
    synth = BeepSynth()
    synth.set_alert(Alert("left", 1.0))
    first = synth.render(10)
    synth.set_alert(None)
    rest = synth.render(CFG.sample_rate)
    n_beep = round(CFG.beep_s * CFG.sample_rate)
    assert first[:, 1].max() == 0 and rest[:, 1].max() == 0
    assert np.abs(rest[: n_beep - 10, 0]).max() > 0  # the beep plays to the end
    assert not rest[n_beep - 10 :].any()  # then silence


def test_new_alert_after_silence_beeps_at_once():
    synth = BeepSynth()
    synth.set_alert(Alert("right", 4.0))
    synth.render(CFG.sample_rate)
    synth.set_alert(None)
    synth.render(2 * CFG.sample_rate)
    synth.set_alert(Alert("right", 4.0))
    out = synth.render(200)
    assert np.abs(out[1:, 1]).max() > 0


def test_render_alerts_length_and_content():
    frame_dt = 1 / 30
    seq = [[Alert("left", 1.0)]] * 30 + [[]] * 30 + [[Alert("right", 1.0), Alert("left", 3.0)]] * 30
    out = render_alerts(seq, frame_dt)
    assert out.shape == (round(90 * frame_dt * CFG.sample_rate), 2)
    sec = CFG.sample_rate
    assert rms(out[:sec, 0]) > 0 and rms(out[:sec, 1]) == 0
    assert rms(out[2 * sec :, 1]) > 0  # nearest alert (right) wins
    assert render_alerts([], frame_dt).shape == (0, 2)
