"""Loader for Stray Scanner recordings from the iPhone 12 Pro (WP 1.3).

Layout of one recording (format: https://github.com/strayrobots/scanner/blob/main/docs/format.md)::

    <recording>/rgb.mp4             HEVC video, 1920x1440
    <recording>/depth/000000.png    LiDAR depth, uint16 millimeters, 256x192
    <recording>/confidence/000000.png  ARKit confidence 0 (low), 1 (medium), 2 (high)
    <recording>/odometry.csv        pose and intrinsics (fx, fy, cx, cy at video resolution) per frame
    <recording>/camera_matrix.csv   one 3x3 intrinsics matrix at video resolution (fallback)

Packed recordings (our Hugging Face dataset) replace the two PNG folders by ``depth.zip``, which holds the
same PNG files byte for byte (``depth/000000.png``, ``confidence/000000.png``, ..., stored without
recompression), so a recording has a few files instead of two per frame. :func:`pack_recording` writes
it; the loader prefers it and falls back to the folders, so a fresh Stray Scanner export works unpacked.

Frame alignment: the video decoders (OpenCV, PyAV, ffmpeg) return one frame fewer than there are depth
maps; the container lists the missing frame, but it is not decodable. Correlating camera rotation
(odometry) with image motion showed that the *first* frame is the missing one: decoded video frame ``k``
belongs to ``depth/<k+1>.png``. The loader detects this from the frame counts (offset 1 if the video has
one frame fewer, offset 0 if the counts match) and raises an error otherwise.
:func:`estimate_frame_offset` repeats the motion check for a recording.

Image, depth and intrinsics are put on one pixel grid: the depth resolution times ``scale`` (default 3,
i.e. 768x576). The image is downsampled with area interpolation; depth and confidence are upsampled
with nearest neighbor, so every LiDAR pixel becomes a ``scale x scale`` block and no depth values are
invented. The ground truth is unreliable on glass, at night and beyond about 5 m.

Gravity: the poses in ``odometry.csv`` (camera to world, quaternion ``qx, qy, qz, qw``) use OpenCV camera
axes (x right, y down, z forward) and a gravity-aligned world with y up, so the up vector in camera
coordinates is the second row of the rotation matrix (:func:`read_up_vectors`). Checked against ground
planes fitted to the LiDAR depth: median angle 1.1 degrees, 90th percentile 4.8 degrees (29 frames).
"""

import csv
import zipfile
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from blindspot.core import Intrinsics, Sample
from blindspot.data.calibration import scale_intrinsics
from blindspot.data.recordings import PACKED_DEPTH, ManifestEntry, parse_recording_name

VIDEO_SIZE = (1920, 1440)  # (width, height) of rgb.mp4, the resolution of the intrinsics


def _mm_to_meters(raw: np.ndarray) -> np.ndarray:
    """Converts uint16 millimeters to float32 meters, NaN where the value is 0."""
    depth = raw.astype(np.float32) / 1000.0
    depth[raw == 0] = np.nan
    return depth


class DepthFrames:
    """Depth and confidence maps of a recording, from ``depth.zip`` if present, otherwise the PNG folders.

    Args:
        recording: Recording folder.
        packed: Use ``depth.zip`` if it exists; ``False`` always reads the folders.

    Attributes:
        indices: Sorted frame numbers of all depth maps.
        packed: True if the maps come from ``depth.zip``.
    """

    def __init__(self, recording: Path, packed: bool = True) -> None:
        """Reads all PNG bytes from ``depth.zip`` (about 20 MB per minute) or lists the folder."""
        self.recording = Path(recording)
        packed_path = self.recording / PACKED_DEPTH
        self.packed = packed and packed_path.is_file()
        self._files: dict[str, bytes] = {}
        if self.packed:
            with zipfile.ZipFile(packed_path) as z:
                self._files = {name: z.read(name) for name in z.namelist() if name.endswith(".png")}
            names = [n for n in self._files if n.startswith("depth/")]
        else:
            names = [p.name for p in (self.recording / "depth").glob("*.png")]
        self.indices = sorted(int(Path(n).stem) for n in names)

    def _read(self, folder: str, d: int) -> Optional[np.ndarray]:
        """Decodes ``<folder>/<d:06d>.png`` unchanged, ``None`` if it does not exist or cannot be read."""
        name = f"{folder}/{d:06d}.png"
        if not self.packed:
            return cv2.imread(str(self.recording / name), cv2.IMREAD_UNCHANGED)
        data = self._files.get(name)
        return None if data is None else cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)

    def depth_mm(self, d: int) -> np.ndarray:
        """Raw depth map of frame ``d`` (uint16 millimeters).

        Raises:
            FileNotFoundError: If the map is missing or cannot be read.
        """
        raw = self._read("depth", d)
        if raw is None:
            raise FileNotFoundError(f"{self.recording}: depth/{d:06d}.png")
        return raw

    def depth(self, d: int) -> np.ndarray:
        """Depth of frame ``d`` in meters (float32, NaN where the value is 0)."""
        return _mm_to_meters(self.depth_mm(d))

    def confidence(self, d: int) -> Optional[np.ndarray]:
        """ARKit confidence of frame ``d`` (uint8), ``None`` if there is none."""
        return self._read("confidence", d)


def pack_recording(recording: Path) -> Path:
    """Packs the depth and confidence PNGs of a recording into ``depth.zip`` (byte for byte, uncompressed).

    The archive is written next to the folders and checked against them; the folders are kept (the loader
    prefers the archive). Packing is deterministic: the same PNGs give a byte-identical archive.

    Args:
        recording: Recording folder with ``depth/`` and usually ``confidence/``.

    Returns:
        Path of ``depth.zip``.

    Raises:
        ValueError: If the depth frames are not consecutive, a confidence map is missing or the check fails.
    """
    recording = Path(recording)
    indices = DepthFrames(recording, packed=False).indices
    if not indices or indices != list(range(len(indices))):
        raise ValueError(f"{recording}/depth must contain consecutive frames 000000.png, 000001.png, ...")
    names = [f"depth/{d:06d}.png" for d in indices]
    if (recording / "confidence").is_dir():
        conf = [f"confidence/{d:06d}.png" for d in indices]
        missing = [n for n in conf if not (recording / n).is_file()]
        if missing:
            raise ValueError(f"{recording}: {len(missing)} confidence maps missing, e.g. {missing[0]}")
        names += conf
    out = recording / PACKED_DEPTH
    tmp = recording / f".{PACKED_DEPTH}.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for name in names:  # fixed time stamp: the same PNGs always give the same archive
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            z.writestr(info, (recording / name).read_bytes())
    with zipfile.ZipFile(tmp) as z:
        if z.namelist() != names or any(z.read(n) != (recording / n).read_bytes() for n in names):
            tmp.unlink()
            raise ValueError(f"{recording}: packed file does not match the PNGs")
    tmp.replace(out)
    return out


def read_intrinsics_table(recording: Path) -> dict[int, Intrinsics]:
    """Reads the per-frame intrinsics from ``odometry.csv`` (at video resolution).

    Args:
        recording: Recording folder.

    Returns:
        Dict mapping frame number to intrinsics; empty if the file or the columns are missing.
    """
    path = Path(recording) / "odometry.csv"
    if not path.is_file():
        return {}
    table = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        if not {"frame", "fx", "fy", "cx", "cy"} <= set(reader.fieldnames or []):
            return {}
        for row in reader:
            table[int(row["frame"])] = Intrinsics(
                float(row["fx"]), float(row["fy"]), float(row["cx"]), float(row["cy"])
            )
    return table


def up_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    """Up vector in camera coordinates from a camera-to-world pose with a y-up world (see module description).

    Args:
        qx: Quaternion x of the pose rotation (the quaternion is normalized here).
        qy: Quaternion y.
        qz: Quaternion z.
        qw: Quaternion w.

    Returns:
        Unit vector (x right, y down, z forward); ``(0, -1, 0)`` for a level camera.
    """
    q = np.array([qx, qy, qz, qw], np.float64)
    x, y, z, w = q / np.linalg.norm(q)
    row = np.array([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)])
    return tuple(float(v) for v in row / np.linalg.norm(row))


def read_up_vectors(recording: Path) -> dict[int, tuple[float, float, float]]:
    """Reads the per-frame up vector (gravity) from the poses in ``odometry.csv``.

    Args:
        recording: Recording folder.

    Returns:
        Dict mapping frame number to the unit up vector in camera coordinates; empty if the file or the
        columns are missing.
    """
    path = Path(recording) / "odometry.csv"
    if not path.is_file():
        return {}
    table = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        if not {"frame", "qx", "qy", "qz", "qw"} <= set(reader.fieldnames or []):
            return {}
        for row in reader:
            table[int(row["frame"])] = up_from_quaternion(*(float(row[k]) for k in ("qx", "qy", "qz", "qw")))
    return table


def read_camera_matrix(recording: Path) -> Intrinsics:
    """Reads the fixed intrinsics from ``camera_matrix.csv`` (at video resolution).

    Args:
        recording: Recording folder.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If the file is not a 3x3 matrix.
    """
    text = (Path(recording) / "camera_matrix.csv").read_text()
    rows = [[float(v) for v in line.split(",")] for line in text.splitlines() if line.strip()]
    if len(rows) != 3 or any(len(r) != 3 for r in rows):
        raise ValueError(f"{recording}/camera_matrix.csv is not a 3x3 matrix")
    return Intrinsics(rows[0][0], rows[1][1], rows[0][2], rows[1][2])


def depth_indices(recording: Path) -> list[int]:
    """Sorted frame numbers of all depth maps of a recording (packed or PNG).

    Args:
        recording: Recording folder.
    """
    return DepthFrames(recording).indices


def iter_video_frames(path: Path, backend: str = "auto") -> Iterator[np.ndarray]:
    """Decodes a video frame by frame.

    Args:
        path: Video file.
        backend: "opencv", "pyav" or "auto" (OpenCV, PyAV if OpenCV cannot open the file or decodes no
            frame, e.g. an OpenCV build without HEVC support).

    Yields:
        Frames as BGR uint8 arrays (H, W, 3).

    Raises:
        RuntimeError: If no backend can decode the video.
    """
    if backend in ("auto", "opencv"):
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if ok:
            while ok:
                yield frame
                ok, frame = cap.read()
            cap.release()
            return
        cap.release()
        if backend == "opencv":
            raise RuntimeError(f"OpenCV cannot decode {path}")
    try:
        import av
    except ImportError:
        raise RuntimeError(
            f"OpenCV cannot decode {path} and PyAV is not installed (uv sync --extra video)"
        ) from None
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="bgr24")


def frame_offset(n_video: int, n_depth: int) -> int:
    """Number of leading depth frames without a video frame (see module description).

    Args:
        n_video: Number of decoded video frames.
        n_depth: Number of depth maps.

    Returns:
        0 if the counts match, 1 if the video has exactly one frame fewer.

    Raises:
        ValueError: For any other difference, because the alignment would be guesswork.
    """
    if n_video == n_depth:
        return 0
    if n_video == n_depth - 1:
        return 1
    raise ValueError(f"{n_video} video frames but {n_depth} depth maps; cannot align image and depth")


def load_recording(
    recording: Path,
    stride: int = 10,
    max_frames: Optional[int] = None,
    scale: int = 3,
    min_confidence: int = 2,
    manifest: Optional[ManifestEntry] = None,
    backend: str = "auto",
) -> list[Sample]:
    """Loads every ``stride``-th frame of a recording as samples on one pixel grid.

    Args:
        recording: Recording folder; its name must follow the naming convention.
        stride: Take every n-th depth frame (frame numbers 0, n, 2n, ... that have a video frame).
        max_frames: Upper limit of loaded frames, ``None`` for all.
        scale: Grid size as a multiple of the depth resolution (256x192); 3 gives 768x576.
        min_confidence: Depth pixels with a lower ARKit confidence become NaN (2 keeps only "high").
        manifest: Manifest entry of the recording, adds ``split`` and ``weather`` tags.
        backend: Video decoder, see :func:`iter_video_frames`.

    Returns:
        Samples with ``frame_id`` ``"<recording>/<depth frame number:06d>"``, the up vector from the
        poses (``None`` without odometry) and the tags ``dataset``, ``recording``, ``env``, ``scene``,
        ``light``, ``obstacles`` (plus ``split``, ``weather`` and ``camera_height_m`` from the manifest).

    Raises:
        ValueError: If the name is invalid, the frame counts cannot be aligned or the video has an
            unexpected resolution.
    """
    recording = Path(recording)
    name = parse_recording_name(recording.name)
    if stride < 1 or scale < 1:
        raise ValueError(f"stride and scale must be >= 1, got {stride}, {scale}")
    frames = DepthFrames(recording)
    depth_ids = frames.indices
    if not depth_ids or depth_ids != list(range(len(depth_ids))):
        raise ValueError(f"{recording}/depth must contain consecutive frames 000000.png, 000001.png, ...")
    k_table = read_intrinsics_table(recording)
    up_table = read_up_vectors(recording)
    k_fixed: Optional[Intrinsics] = None
    depth_h, depth_w = frames.depth_mm(0).shape
    grid_w, grid_h = depth_w * scale, depth_h * scale

    # The offset is only known after decoding (it depends on the frame count), so keep the resized
    # frames for both possible offsets and pick afterwards.
    wanted = {d for d in depth_ids[::stride]}
    kept: dict[int, np.ndarray] = {}
    n_video = 0
    for v, bgr in enumerate(iter_video_frames(recording / "rgb.mp4", backend)):
        if v == 0 and (bgr.shape[1], bgr.shape[0]) != VIDEO_SIZE:
            raise ValueError(f"{recording}/rgb.mp4 is {bgr.shape[1]}x{bgr.shape[0]}, expected {VIDEO_SIZE}")
        if v in wanted or v + 1 in wanted:
            kept[v] = cv2.cvtColor(
                cv2.resize(bgr, (grid_w, grid_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            )
        n_video += 1
    offset = frame_offset(n_video, len(depth_ids))

    tags = {"dataset": "iphone", "recording": recording.name, **name.tags}
    if manifest is not None:
        tags |= {"split": manifest.split, **({"weather": manifest.weather} if manifest.weather else {})}
        if manifest.camera_height_m is not None:
            tags["camera_height_m"] = f"{manifest.camera_height_m:g}"
    sx, sy = grid_w / VIDEO_SIZE[0], grid_h / VIDEO_SIZE[1]
    samples = []
    for d in sorted(wanted):
        if d - offset not in kept:
            continue  # first depth frame without video frame
        depth = frames.depth(d)
        conf = frames.confidence(d)
        if conf is not None:
            depth[conf < min_confidence] = np.nan
        depth = cv2.resize(depth, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
        k = k_table.get(d)
        if k is None:
            k_fixed = k_fixed or read_camera_matrix(recording)
            k = k_fixed
        samples.append(
            Sample(
                frame_id=f"{recording.name}/{d:06d}",
                rgb=kept[d - offset],
                depth=depth,
                intrinsics=scale_intrinsics(k, sx, sy),
                tags=dict(tags),
                up=up_table.get(d),
            )
        )
        if max_frames is not None and len(samples) >= max_frames:
            break
    return samples


def estimate_frame_offset(recording: Path, max_lag: int = 2) -> tuple[int, dict[int, float]]:
    """Estimates the video-to-depth frame offset from motion (diagnostic, slow: decodes the whole video).

    Correlates the rotation angle between consecutive odometry poses with the median optical flow
    between consecutive video frames for several lags. The lag with the highest correlation is the
    offset: video frame ``k`` belongs to depth frame ``k + lag``. Recordings without much rotation
    give low correlations for every lag and no reliable answer.

    Args:
        recording: Recording folder.
        max_lag: Lags from ``-max_lag`` to ``max_lag`` are tested.

    Returns:
        (best lag, dict lag -> correlation coefficient).
    """
    with open(Path(recording) / "odometry.csv", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    q = np.array([[float(r[k]) for k in ("qx", "qy", "qz", "qw")] for r in rows])
    rot = 2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0, 1))
    motion, prev = [], None
    for bgr in iter_video_frames(Path(recording) / "rgb.mp4"):
        gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 120)).astype(np.float32)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            motion.append(float(np.median(np.linalg.norm(flow, axis=2))))
        prev = gray
    corr = {}
    for lag in range(-max_lag, max_lag + 1):
        pairs = [(m, rot[i + lag]) for i, m in enumerate(motion) if 0 <= i + lag < len(rot)]
        a, b = np.array(pairs).T
        corr[lag] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    best = max(corr, key=lambda k: -np.inf if np.isnan(corr[k]) else corr[k])
    return best, corr
