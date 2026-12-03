"""Ground scaling (WP 2.2): metric depth from the ground plane and the known camera height.

The camera height ``H`` above the ground is measured on the body. If the ground can be found in a
prediction, comparing its distance to the camera with ``H`` gives the metric scale, per frame and without
the ground truth.

Camera coordinates as in :mod:`blindspot.alerts.corridor`: x right, y down, z forward. A pixel (u, v) has
the ray ``r = ((u - cx) / fx, (v - cy) / fy, 1)`` and the 3D point ``P = d * r`` for depth ``d``. ``up`` is
the unit vector pointing up (against gravity) in camera coordinates; a level camera has
``up = (0, -1, 0)``. Ground points satisfy ``up . P = -H``.

Two cases:

* **Metric models** (:func:`fit_scale`) predict depth up to one unknown factor. A plane is fitted with
  RANSAC to the back-projected points in the lower part of the image; its distance to the camera is the
  predicted camera height ``h``. Because back-projection is linear in depth, ``s = H / h`` corrects the
  whole depth map: ``d_metric = s * d``.
* **Relative models** (:func:`fit_disparity`) predict disparity up to scale *and* shift:
  ``1 / d = a * D + b`` with ``D = 1 / pseudo-depth``. On the ground ``1 / d = -(up . r) / H``, a linear
  function of the pixel position. The prediction alone shows a linear function as well, but with three
  observable numbers for four unknowns (a, b and the two angles of the normal): the horizon cannot be
  located. The normal must therefore come from gravity (ARKit or SANPO poses offline, the IMU live); then
  ``a`` and ``b`` follow from a robust line fit of ``-(up . r) / H`` against ``D`` over the ground pixels.

Without a gravity measurement, a level camera (``up = (0, -1, 0)``) is assumed. For metric models the
expected ``up`` only bounds the plane normal (``max_tilt_deg``), so a wall is not taken for the ground;
for relative models it is the normal itself, so a wrong pitch directly biases the scale.

A fit fails if too few ground pixels agree, the plane is tilted too much or the scale is implausible.
:class:`GroundScaler` then falls back to the raw prediction (metric models) or to the last valid fit of
the same sequence (relative models, no depth at all before the first valid fit). Reusing the last fit for
metric models was worse on our recordings: a wrong fit (a table, a stair tread) was carried over many
frames, while the raw metric scale is rarely off by more than a factor of two.

The main failure is a horizontal surface that is not the ground. A chest camera looking straight ahead
sees the floor only from about 2.6 m on (half vertical field of view about 26 degrees at 1.3 m height),
so indoors a table or a step often fills the lower image instead and gives a scale of 2 to 3.
``scale_range`` rejects such fits for metric models, whose raw scale is a usable prior.

All of this is NumPy only, so it runs in the core environment and can be ported to the phone.
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np

from blindspot.core import Intrinsics

LEVEL_UP = (0.0, -1.0, 0.0)  # up vector of a camera looking straight ahead, in camera coordinates
_MIN_DISPARITY = 1e-3  # 1 / 1000 m, keeps the depth of relative models finite where a * D + b <= 0


@dataclass(frozen=True)
class GroundConfig:
    """Parameters of the ground fit.

    Attributes:
        min_row_frac: Ground candidates are pixels below this fraction of the image height.
        min_below_horizon_deg: Candidate rays must point at least this far below the horizon (from
            ``up``); rays close to the horizon hit the ground far away, where the prediction is noisy.
        max_points: Candidates are subsampled to at most this many points (speed).
        iterations: RANSAC hypotheses.
        inlier_tol: A point is ground if its height above the plane is below this fraction of the camera
            height (metric) or its fitted disparity is within this relative error (relative).
        max_tilt_deg: Largest angle between the plane normal and the expected ``up`` (metric models).
        min_inlier_frac: Smallest share of the candidates that must be ground for a valid fit.
        min_inliers: Smallest number of ground points for a valid fit.
        scale_range: Plausible range of the metric scale factor ``s`` (metric models). The oracle scale of
            the models that use the focal length lies within about 0.5 to 1.3 on our recordings; a table
            taken for the ground gives 2 to 3.
        seed: Random seed of RANSAC; fixed, so a frame always gets the same fit.
    """

    min_row_frac: float = 0.6
    min_below_horizon_deg: float = 2.0
    max_points: int = 3000
    iterations: int = 200
    inlier_tol: float = 0.05
    max_tilt_deg: float = 20.0
    min_inlier_frac: float = 0.15
    min_inliers: int = 100
    scale_range: tuple[float, float] = (0.5, 1.6)
    seed: int = 0

    def to_dict(self) -> dict:
        """Plain dict for reports."""
        return asdict(self)


@dataclass(frozen=True)
class GroundFit:
    """Result of a ground fit for one frame.

    Attributes:
        form: "scale" (metric models: ``d * scale``) or "disparity" (relative models:
            ``1 / (scale * D + shift)``).
        ok: True if the fit passed all checks.
        scale: Depth scale ``s`` (metric) or disparity scale ``a`` (relative); NaN if no fit.
        shift: Disparity shift ``b`` (relative), 0 for metric models.
        normal: Unit plane normal pointing up, in camera coordinates (the fitted plane for metric models,
            the given ``up`` for relative ones); ``None`` if no plane was found.
        camera_height_pred: Distance of the camera to the fitted plane in prediction units (metric only).
        n_candidates: Candidate ground pixels used for the fit (after subsampling).
        n_inliers: Pixels that agree with the fit.
        reason: Why the fit failed, empty if ``ok``.
        source: How the depth was obtained: "fit", "raw" (unscaled metric prediction), "previous" (last
            valid fit of the sequence, relative models) or "none" (no depth, relative model without any
            valid fit yet).
    """

    form: str
    ok: bool
    scale: float = float("nan")
    shift: float = 0.0
    normal: Optional[tuple[float, float, float]] = None
    camera_height_pred: float = float("nan")
    n_candidates: int = 0
    n_inliers: int = 0
    reason: str = ""
    source: str = "fit"

    @property
    def inlier_frac(self) -> float:
        """Share of the candidates that agree with the fit (NaN without candidates)."""
        return self.n_inliers / self.n_candidates if self.n_candidates else float("nan")

    @property
    def pitch_deg(self) -> float:
        """Camera pitch implied by the normal (positive = looking down), NaN without a normal."""
        if self.normal is None:
            return float("nan")
        return math.degrees(math.asin(max(-1.0, min(1.0, -self.normal[2]))))

    def to_dict(self) -> dict:
        """Plain dict for reports."""
        return {**asdict(self), "inlier_frac": self.inlier_frac, "pitch_deg": self.pitch_deg}


def pixel_rays(shape: tuple[int, int], k: Intrinsics) -> np.ndarray:
    """Viewing rays ``((u - cx) / fx, (v - cy) / fy, 1)`` of all pixels, shape (H, W, 3), float32."""
    h, w = shape
    u = (np.arange(w, dtype=np.float32) - k.cx) / k.fx
    v = (np.arange(h, dtype=np.float32) - k.cy) / k.fy
    rays = np.empty((h, w, 3), np.float32)
    rays[..., 0] = u[None, :]
    rays[..., 1] = v[:, None]
    rays[..., 2] = 1.0
    return rays


def _unit(v: Sequence[float]) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0:
        raise ValueError(f"up vector {tuple(v)} has no direction")
    return v / n


def _candidates(
    values: np.ndarray, k: Intrinsics, up: np.ndarray, cfg: GroundConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Rays and values of the candidate ground pixels, subsampled to ``cfg.max_points``.

    Args:
        values: Per-pixel prediction (depth or disparity), shape (H, W); invalid where not finite or <= 0.
        k: Intrinsics at the resolution of ``values``.
        up: Unit up vector.
        cfg: Fit parameters.

    Returns:
        (rays (N, 3) float64, values (N,) float64).
    """
    h, w = values.shape
    rays = pixel_rays((h, w), k)
    below = -(rays @ up.astype(np.float32)) / np.linalg.norm(rays, axis=2)  # sin of angle below horizon
    mask = np.zeros((h, w), bool)
    mask[int(math.ceil(cfg.min_row_frac * h)) :, :] = True
    with np.errstate(invalid="ignore"):
        mask &= (
            np.isfinite(values) & (values > 0) & (below > math.sin(math.radians(cfg.min_below_horizon_deg)))
        )
    idx = np.flatnonzero(mask)
    if idx.size > cfg.max_points:
        idx = np.random.default_rng(cfg.seed).choice(idx, cfg.max_points, replace=False)
        idx.sort()
    return rays.reshape(-1, 3)[idx].astype(np.float64), values.reshape(-1)[idx].astype(np.float64)


def _plane_residuals(points: np.ndarray, normal: np.ndarray, height: float) -> np.ndarray:
    """Height of the points above the plane ``normal . P = -height``, relative to ``height``."""
    return np.abs(points @ normal + height) / height


def _refine_plane(points: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane through ``points``: (unit normal pointing along ``up``, camera distance)."""
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
    normal = vt[-1]
    if normal @ up < 0:
        normal = -normal
    return normal, float(-normal @ centroid)


def fit_scale(
    depth: np.ndarray,
    k: Intrinsics,
    camera_height_m: float,
    cfg: GroundConfig = GroundConfig(),
    up: Optional[Sequence[float]] = None,
) -> GroundFit:
    """Metric scale of a depth map from a RANSAC ground plane (see module description).

    Args:
        depth: Predicted depth (meters up to an unknown factor), shape (H, W); NaN or <= 0 is ignored.
        k: Intrinsics at the resolution of ``depth``.
        camera_height_m: Height of the camera above the ground in meters.
        cfg: Fit parameters.
        up: Measured up vector in camera coordinates (gravity); ``None`` assumes a level camera.

    Returns:
        The fit; ``ok`` is False (with a ``reason``) if no plausible ground plane was found.
    """
    up_v = _unit(LEVEL_UP if up is None else up)
    rays, d = _candidates(depth, k, up_v, cfg)
    points = rays * d[:, None]
    n = len(points)
    if n < max(3, cfg.min_inliers):
        return GroundFit("scale", False, n_candidates=n, reason="too few ground candidates")

    # Hypotheses from random point triples, evaluated all at once.
    rng = np.random.default_rng(cfg.seed)
    triples = points[rng.integers(0, n, size=(cfg.iterations, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    usable = norms > 1e-12
    normals[usable] /= norms[usable, None]
    normals *= np.where(normals @ up_v < 0, -1.0, 1.0)[:, None]
    heights = -np.einsum("ij,ij->i", normals, triples[:, 0])
    cos_tilt = math.cos(math.radians(cfg.max_tilt_deg))
    usable &= (normals @ up_v >= cos_tilt) & (heights > 1e-6)
    if not usable.any():
        return GroundFit("scale", False, n_candidates=n, reason="no plane close to horizontal")
    normals, heights = normals[usable], heights[usable]
    with np.errstate(divide="ignore", invalid="ignore"):
        residuals = np.abs(points @ normals.T + heights) / heights
    counts = (residuals < cfg.inlier_tol).sum(axis=0)
    best = int(np.argmax(counts))
    inliers = residuals[:, best] < cfg.inlier_tol

    # Two least-squares refinements on the inliers.
    normal, height = normals[best], float(heights[best])
    for _ in range(2):
        if inliers.sum() < 3:
            break
        normal, height = _refine_plane(points[inliers], up_v)
        if height <= 0:
            break
        inliers = _plane_residuals(points, normal, height) < cfg.inlier_tol
    n_in = int(inliers.sum())
    scale = camera_height_m / height if height > 0 else float("nan")
    fit = GroundFit(
        "scale",
        True,
        scale=float(scale),
        normal=tuple(float(x) for x in normal),
        camera_height_pred=height,
        n_candidates=n,
        n_inliers=n_in,
    )
    reason = ""
    if height <= 0:
        reason = "plane above the camera"
    elif normal @ up_v < cos_tilt:
        reason = f"plane tilted more than {cfg.max_tilt_deg:g} degrees"
    elif n_in < cfg.min_inliers or n_in < cfg.min_inlier_frac * n:
        reason = f"only {n_in} of {n} candidates on the plane"
    elif not cfg.scale_range[0] <= scale <= cfg.scale_range[1]:
        reason = f"scale {scale:.2f} outside {cfg.scale_range}"
    if reason:
        return GroundFit(**{**asdict(fit), "ok": False, "reason": reason})
    return fit


def fit_disparity(
    pseudo_depth: np.ndarray,
    k: Intrinsics,
    camera_height_m: float,
    cfg: GroundConfig = GroundConfig(),
    up: Optional[Sequence[float]] = None,
) -> GroundFit:
    """Disparity scale and shift of a relative model from the ground and a known normal.

    Fits ``a * D + b = -(up . r) / H`` over the ground pixels with ``D = 1 / pseudo_depth``: RANSAC on
    pairs of pixels, then least squares in relative error on the inliers.

    Args:
        pseudo_depth: Prediction of a relative model (1 / relative disparity), shape (H, W).
        k: Intrinsics at the resolution of ``pseudo_depth``.
        camera_height_m: Height of the camera above the ground in meters.
        cfg: Fit parameters (``max_tilt_deg`` and ``scale_range`` are not used).
        up: Measured up vector in camera coordinates (gravity); ``None`` assumes a level camera.

    Returns:
        The fit; ``ok`` is False (with a ``reason``) if the ground pixels do not agree on a line.
    """
    up_v = _unit(LEVEL_UP if up is None else up)
    with np.errstate(divide="ignore", invalid="ignore"):
        disparity = np.where(pseudo_depth > 0, 1.0 / pseudo_depth, np.nan)
    rays, x = _candidates(disparity, k, up_v, cfg)
    target = -(rays @ up_v) / camera_height_m  # true ground disparity of every candidate pixel
    n = len(x)
    normal = tuple(float(v) for v in up_v)
    if n < max(2, cfg.min_inliers):
        return GroundFit(
            "disparity", False, normal=normal, n_candidates=n, reason="too few ground candidates"
        )

    rng = np.random.default_rng(cfg.seed)
    pairs = rng.integers(0, n, size=(cfg.iterations, 2))
    x1, x2, y1, y2 = x[pairs[:, 0]], x[pairs[:, 1]], target[pairs[:, 0]], target[pairs[:, 1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (y1 - y2) / (x1 - x2)
    b = y1 - a * x1
    usable = np.isfinite(a) & (a > 0)
    if not usable.any():
        return GroundFit("disparity", False, normal=normal, n_candidates=n, reason="no increasing line")
    a, b = a[usable], b[usable]
    residuals = np.abs(np.outer(x, a) + b - target[:, None]) / target[:, None]
    best = int(np.argmax((residuals < cfg.inlier_tol).sum(axis=0)))
    inliers = residuals[:, best] < cfg.inlier_tol
    scale, shift = float(a[best]), float(b[best])
    for _ in range(2):
        if inliers.sum() < 2:
            break
        w = 1.0 / target[inliers]  # minimizes the relative error
        design = np.stack([x[inliers] * w, w], axis=1)
        (scale, shift), *_ = np.linalg.lstsq(design, target[inliers] * w, rcond=None)
        scale, shift = float(scale), float(shift)
        inliers = np.abs(scale * x + shift - target) / target < cfg.inlier_tol
    n_in = int(inliers.sum())
    fit = GroundFit("disparity", True, scale, shift, normal, n_candidates=n, n_inliers=n_in)
    reason = ""
    if not scale > 0:
        reason = "disparity scale not positive"
    elif n_in < cfg.min_inliers or n_in < cfg.min_inlier_frac * n:
        reason = f"only {n_in} of {n} candidates on the line"
    if reason:
        return GroundFit(**{**asdict(fit), "ok": False, "reason": reason})
    return fit


def apply_fit(pred: np.ndarray, fit: GroundFit) -> np.ndarray:
    """Metric depth from a prediction and a fit (all NaN if the fit has no parameters).

    Args:
        pred: Depth (metric model) or pseudo-depth (relative model), shape (H, W).
        fit: Result of :func:`fit_scale` or :func:`fit_disparity` (``ok`` is not checked).

    Returns:
        float32 depth in meters.
    """
    pred = pred.astype(np.float32, copy=False)
    if not math.isfinite(fit.scale):
        return np.full(pred.shape, np.nan, np.float32)
    if fit.form == "scale":
        return (pred * np.float32(fit.scale)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        disparity = fit.scale / pred + fit.shift
    disparity = np.where(np.isfinite(disparity), np.maximum(disparity, _MIN_DISPARITY), np.nan)
    return (1.0 / disparity).astype(np.float32)


@dataclass
class GroundScaler:
    """Ground scaling of one model over a sequence of frames, with fallback (see module description).

    Use one scaler per model and recording (or live session); call :meth:`reset` when a new sequence
    starts. Only relative models use the previous fit as fallback; metric models fall back to raw.

    Args:
        kind: "metric" or "relative" (model kind from the registry).
        cfg: Fit parameters.
    """

    kind: str
    cfg: GroundConfig = field(default_factory=GroundConfig)
    last_valid: Optional[GroundFit] = None

    def __post_init__(self) -> None:
        """Checks the model kind."""
        if self.kind not in ("metric", "relative"):
            raise ValueError(f"kind must be 'metric' or 'relative', got {self.kind!r}")

    def reset(self) -> None:
        """Forgets the last valid fit (new sequence)."""
        self.last_valid = None

    def fit(
        self,
        pred: np.ndarray,
        k: Intrinsics,
        camera_height_m: float,
        up: Optional[Sequence[float]] = None,
    ) -> GroundFit:
        """Fits one frame; on failure returns the fallback fit, with the failed fit's diagnostics.

        Args:
            pred: Prediction of the model, shape (H, W).
            k: Intrinsics at the resolution of ``pred``.
            camera_height_m: Height of the camera above the ground in meters.
            up: Measured up vector in camera coordinates, ``None`` for a level camera.

        Returns:
            A fit whose ``source`` tells whether it is this frame's fit or a fallback; ``ok`` and
            ``reason`` always describe this frame's own fit.
        """
        fn = fit_scale if self.kind == "metric" else fit_disparity
        fit = fn(pred, k, camera_height_m, self.cfg, up)
        if fit.ok:
            self.last_valid = fit
            return fit
        diag = {
            "ok": False,
            "reason": fit.reason,
            "n_candidates": fit.n_candidates,
            "n_inliers": fit.n_inliers,
        }
        if self.kind == "metric":
            return GroundFit(**{**asdict(fit), **diag, "scale": 1.0, "source": "raw"})
        if self.last_valid is not None:
            return GroundFit(**{**asdict(self.last_valid), **diag, "source": "previous"})
        return GroundFit(**{**asdict(fit), **diag, "scale": float("nan"), "source": "none"})

    def __call__(
        self,
        pred: np.ndarray,
        k: Intrinsics,
        camera_height_m: float,
        up: Optional[Sequence[float]] = None,
    ) -> tuple[np.ndarray, GroundFit]:
        """Metric depth of one frame: (depth in meters, fit), see :meth:`fit`."""
        fit = self.fit(pred, k, camera_height_m, up)
        return apply_fit(pred, fit), fit
