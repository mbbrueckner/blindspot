"""Puts the stereo beeps (WP 3.2) of an own recording on its video, to watch and hear them together.

The alerts come from the corridor logic (WP 3.1) on the LiDAR reference depth, so the result is what a
perfect depth model would sound like. Use headphones: the side of the beep is the direction. Example::

    uv run python scripts/audio_demo.py in_corridor_day_wall_01
    uv run python scripts/audio_demo.py data/iPhone/in_corridor_day_wall_01 -o walk.mp4

Needs ``ffmpeg`` on the PATH. The video is copied without re-encoding; the beeps are placed at the
timestamp of every frame, because the recordings have a variable frame rate.
"""

import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from blindspot.alerts import corridor_alerts  # noqa: E402
from blindspot.audio import AudioConfig, BeepSynth, select_alert  # noqa: E402
from blindspot.data.stray import load_recording  # noqa: E402


def frame_times(video: Path) -> np.ndarray:
    """Presentation time of every decodable frame of a video in seconds."""
    cmd = "ffprobe -v error -select_streams v:0 -show_entries frame=pts_time -of csv=p=0".split()
    out = subprocess.run(
        [*cmd, str(video)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return np.array([float(line.strip(",")) for line in out.split()])


def main() -> None:
    """Computes the alerts per frame, renders the beeps and muxes them with the video."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recording", help="recording folder or its name in data/iPhone")
    ap.add_argument("-o", "--out", type=Path, help="output video (default: results/<recording>_audio.mp4)")
    args = ap.parse_args()

    rec = Path(args.recording)
    if not rec.is_dir():
        rec = ROOT / "data" / "iPhone" / args.recording
    out = args.out or ROOT / "results" / f"{rec.name}_audio.mp4"

    # Every frame at depth resolution (scale 1) is enough for the alerts and keeps memory low.
    samples = load_recording(rec, stride=1, scale=1)
    times = frame_times(rec / "rgb.mp4")
    if len(times) != len(samples):
        sys.exit(f"{len(samples)} depth frames but {len(times)} video frames in {rec}")
    alert_seq = [corridor_alerts(s.depth, s.intrinsics) for s in samples]

    # Each frame's alert plays from its timestamp until the next frame.
    cfg = AudioConfig()
    end = times[-1] + np.median(np.diff(times))
    bounds = np.round(np.append(times, end) * cfg.sample_rate).astype(int)
    bounds[0] = 0
    synth = BeepSynth(cfg)
    blocks = []
    for alerts, a, b in zip(alert_seq, bounds[:-1], bounds[1:]):
        synth.set_alert(select_alert(alerts))
        blocks.append(synth.render(b - a))
    pcm = (np.clip(np.concatenate(blocks), -1.0, 1.0) * 32767).astype("<i2")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "beeps.wav"
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(cfg.sample_rate)
            f.writeframes(pcm.tobytes())
        inputs = ["-i", str(rec / "rgb.mp4"), "-i", str(wav)]
        codecs = "-map 0:v:0 -map 1:a:0 -c:v copy -tag:v hvc1 -c:a aac -b:a 192k".split()
        subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, *codecs, str(out)], check=True)
    n_alert = sum(1 for a in alert_seq if a)
    print(f"{len(samples)} frames ({end:.1f} s), {n_alert} with an alert -> {out}")


if __name__ == "__main__":
    main()
