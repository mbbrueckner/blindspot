"""Stereo beeps from alerts (WP 3.2): direction by left/right panning, distance by beep rate.

Only the nearest alert is played, like a parking sensor: one beep stream whose side tells the direction
(left, center, right) and whose rate tells the distance. The interval between two beep onsets grows
linearly from ``min_interval_s`` at ``near_m`` to ``max_interval_s`` at ``far_m`` and is clamped outside.
Below ``continuous_m`` the beeps follow each other without a pause (near-continuous tone).

Panning is constant-power: the gains ``(cos θ, sin θ)`` with ``θ = (pan + 1) π / 4`` keep the loudness
equal on every side; center plays both ears at about 0.707.

:class:`BeepSynth` generates the samples block by block for both live output (sound card callback, see
:mod:`blindspot.audio.player`) and offline rendering (WAV, tests). The result does not depend on the
block size. A new alert changes the rate at once, a beep already playing finishes on its side.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from blindspot.core import DIRECTIONS, Alert


@dataclass(frozen=True)
class AudioConfig:
    """Parameters of the beep sound and the distance mapping.

    Attributes:
        sample_rate: Samples per second.
        tone_hz: Pitch of the beep.
        beep_s: Length of one beep.
        fade_s: Linear fade in and out of every beep, avoids clicks.
        volume: Peak amplitude of a beep (1.0 = full scale).
        near_m: At this distance and closer the beeps come at ``min_interval_s``.
        far_m: At this distance and farther the beeps come at ``max_interval_s`` (the corridor's
            ``warn_range_m``).
        min_interval_s: Time between beep onsets for the nearest obstacles.
        max_interval_s: Time between beep onsets for the farthest obstacles.
        continuous_m: Closer than this the beeps follow without a pause; 0 switches this off.
        pan_strength: 1.0 plays left and right alerts on one ear only; smaller values keep some
            sound on the other ear.
    """

    sample_rate: int = 44100
    tone_hz: float = 880.0
    beep_s: float = 0.06
    fade_s: float = 0.005
    volume: float = 0.5
    near_m: float = 0.5
    far_m: float = 5.0
    min_interval_s: float = 0.12
    max_interval_s: float = 1.0
    continuous_m: float = 0.0
    pan_strength: float = 1.0

    def to_dict(self) -> dict:
        """Plain dict for reports."""
        return asdict(self)


def beep_interval(distance_m: float, cfg: AudioConfig = AudioConfig()) -> float:
    """Time between two beep onsets for an obstacle at ``distance_m``.

    Args:
        distance_m: Distance to the obstacle in meters.
        cfg: Audio parameters.

    Returns:
        Interval in seconds, never shorter than one beep.
    """
    if distance_m < cfg.continuous_m:
        return cfg.beep_s
    d = min(max(distance_m, cfg.near_m), cfg.far_m)
    frac = (d - cfg.near_m) / (cfg.far_m - cfg.near_m)
    return max(cfg.beep_s, cfg.min_interval_s + frac * (cfg.max_interval_s - cfg.min_interval_s))


def pan_gains(direction: str, cfg: AudioConfig = AudioConfig()) -> tuple[float, float]:
    """Constant-power gains of the left and right channel for a direction.

    Args:
        direction: "left", "center" or "right".
        cfg: Audio parameters (``pan_strength``).

    Returns:
        (left gain, right gain), with left² + right² = 1.

    Raises:
        ValueError: If the direction is unknown.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"Unknown direction {direction!r}, expected one of {DIRECTIONS}")
    pan = (DIRECTIONS.index(direction) - 1) * cfg.pan_strength
    theta = (pan + 1) * math.pi / 4
    return math.cos(theta), math.sin(theta)


def select_alert(alerts: Iterable[Alert]) -> Optional[Alert]:
    """The alert that is played: the nearest one.

    Args:
        alerts: Alerts of one frame, in any order.

    Returns:
        The alert with the smallest distance, ``None`` if there is none.
    """
    return min(alerts, key=lambda a: a.distance_m, default=None)


def beep(cfg: AudioConfig = AudioConfig()) -> np.ndarray:
    """One mono beep: a sine with linear fade in and out.

    Args:
        cfg: Audio parameters.

    Returns:
        float32 array of ``round(beep_s * sample_rate)`` samples, peak at most ``volume``.
    """
    n = max(1, round(cfg.beep_s * cfg.sample_rate))
    t = np.arange(n) / cfg.sample_rate
    wave = cfg.volume * np.sin(2 * np.pi * cfg.tone_hz * t)
    n_fade = min(round(cfg.fade_s * cfg.sample_rate), n // 2)
    if n_fade > 0:
        ramp = np.linspace(0.0, 1.0, n_fade, endpoint=False)
        wave[:n_fade] *= ramp
        wave[n - n_fade :] *= ramp[::-1]
    return wave.astype(np.float32)


class BeepSynth:
    """Generates the stereo beep stream for the current alert, block by block.

    Call :meth:`set_alert` whenever a new frame has been processed and :meth:`render` whenever the sound
    card (or the offline renderer) needs samples.
    """

    def __init__(self, cfg: AudioConfig = AudioConfig()):
        """Prepares the beep.

        Args:
            cfg: Audio parameters.
        """
        self.cfg = cfg
        self._beep = beep(cfg)
        self._alert: Optional[Alert] = None
        self._interval = 0
        self._pos: Optional[int] = None  # position inside the beep that is playing
        self._gains = np.zeros(2, dtype=np.float32)  # gains of the beep that is playing
        self._next_gains = np.zeros(2, dtype=np.float32)  # gains of the current alert
        self._since: Optional[int] = None  # samples since the last onset, None before the first beep

    @property
    def alert(self) -> Optional[Alert]:
        """The alert that is currently played."""
        return self._alert

    def set_alert(self, alert: Optional[Alert]) -> None:
        """Sets the alert to play; ``None`` stops new beeps (a playing beep finishes).

        Args:
            alert: The alert, usually :func:`select_alert` of a frame.
        """
        if alert is not None:
            interval = round(beep_interval(alert.distance_m, self.cfg) * self.cfg.sample_rate)
            self._interval = max(interval, len(self._beep))
            self._next_gains = np.array(pan_gains(alert.direction, self.cfg), dtype=np.float32)
        self._alert = alert

    def render(self, frames: int) -> np.ndarray:
        """The next ``frames`` samples.

        A beep starts when an alert is set and at least one interval has passed since the last onset
        (immediately for the first alert). The interval timer keeps running without an alert, so a
        flickering alert keeps its rhythm.

        Args:
            frames: Number of samples.

        Returns:
            float32 array of shape (frames, 2), columns left and right.
        """
        out = np.zeros((frames, 2), dtype=np.float32)
        n_beep = len(self._beep)
        i = 0
        while i < frames:
            if self._alert is not None and (self._since is None or self._since >= self._interval):
                self._pos, self._since = 0, 0
                self._gains = self._next_gains
            n = frames - i
            if self._pos is not None:
                n = min(n, n_beep - self._pos)
            if self._alert is not None:
                n = min(n, self._interval - self._since)
            if self._pos is not None:
                out[i : i + n] = self._beep[self._pos : self._pos + n, None] * self._gains
                self._pos += n
                if self._pos >= n_beep:
                    self._pos = None
            if self._since is not None:
                self._since += n
            i += n
        return out


def render_alerts(
    alert_seq: Sequence[Sequence[Alert]], frame_dt: float, cfg: AudioConfig = AudioConfig()
) -> np.ndarray:
    """Offline rendering: the audio for a sequence of frames, one list of alerts per frame.

    Args:
        alert_seq: Alerts per frame (empty list = corridor free).
        frame_dt: Time between frames in seconds.
        cfg: Audio parameters.

    Returns:
        float32 array of shape (round(len(alert_seq) * frame_dt * sample_rate), 2).
    """
    synth = BeepSynth(cfg)
    blocks = []
    for k, alerts in enumerate(alert_seq):
        synth.set_alert(select_alert(alerts))
        n = round((k + 1) * frame_dt * cfg.sample_rate) - round(k * frame_dt * cfg.sample_rate)
        blocks.append(synth.render(n))
    return np.concatenate(blocks) if blocks else np.zeros((0, 2), dtype=np.float32)
