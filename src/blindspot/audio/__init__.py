"""Stereo audio feedback (WP 3.2): the nearest alert as beeps, direction by panning, distance by rate.

:mod:`~blindspot.audio.beeps` is pure numpy (offline rendering, tests); :mod:`~blindspot.audio.player`
plays live and needs the optional ``audio`` extra only when a player is created.
"""

from blindspot.audio.beeps import (
    AudioConfig,
    BeepSynth,
    beep,
    beep_interval,
    pan_gains,
    render_alerts,
    select_alert,
)
from blindspot.audio.player import BeepPlayer

__all__ = [
    "AudioConfig",
    "BeepPlayer",
    "BeepSynth",
    "beep",
    "beep_interval",
    "pan_gains",
    "render_alerts",
    "select_alert",
]
