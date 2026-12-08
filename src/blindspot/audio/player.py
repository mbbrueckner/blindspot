"""Live stereo output of the beeps (WP 3.2) through the sound card.

Needs the optional ``audio`` extra (``sounddevice``, PortAudio); it is imported only when a player is
created, so the rest of the package and the tests run without it. The real-time loop (WP 3.3) calls
:meth:`BeepPlayer.update` once per processed frame; the sound card pulls the samples in its own thread.
"""

import threading
from collections.abc import Iterable
from typing import Optional, Union

import numpy as np

from blindspot.audio.beeps import AudioConfig, BeepSynth, select_alert
from blindspot.core import Alert


class BeepPlayer:
    """Plays the beep stream of the nearest alert live; use it as a context manager.

    Example::

        with BeepPlayer() as player:
            for frame in camera:
                player.update(corridor_alerts(depth_of(frame), k))
    """

    def __init__(
        self,
        cfg: AudioConfig = AudioConfig(),
        device: Optional[Union[int, str]] = None,
        latency: Union[str, float] = "low",
    ):
        """Opens the output stream (not started yet).

        Args:
            cfg: Audio parameters.
            device: Output device index or name; ``None`` uses the system default.
            latency: Output latency for PortAudio, "low", "high" or seconds.

        Raises:
            ImportError: If ``sounddevice`` is not installed (``uv sync --extra audio``).
        """
        try:
            import sounddevice as sd
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("Live audio needs the 'audio' extra: uv sync --extra audio") from e
        self.cfg = cfg
        self._synth = BeepSynth(cfg)
        self._lock = threading.Lock()
        self._stream = sd.OutputStream(
            samplerate=cfg.sample_rate,
            channels=2,
            dtype="float32",
            device=device,
            latency=latency,
            callback=self._callback,
        )

    def _callback(self, outdata: np.ndarray, frames: int, time, status) -> None:
        """Called by PortAudio in its own thread: fills the output buffer."""
        with self._lock:
            outdata[:] = self._synth.render(frames)

    def update(self, alerts: Iterable[Alert]) -> None:
        """Plays the nearest of these alerts from now on (empty = silence after the current beep).

        Args:
            alerts: Alerts of the latest frame.
        """
        alert = select_alert(alerts)
        with self._lock:
            self._synth.set_alert(alert)

    @property
    def output_latency_s(self) -> float:
        """Latency of the sound card output in seconds, as reported by PortAudio."""
        return float(self._stream.latency)

    def start(self) -> None:
        """Starts the output."""
        self._stream.start()

    def stop(self) -> None:
        """Stops the output and closes the stream."""
        self._stream.stop()
        self._stream.close()

    def __enter__(self) -> "BeepPlayer":
        """Starts the output."""
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        """Stops the output."""
        self.stop()
