"""Fine-tunes ZipDepth to metric depth on frames with reference depth (WP 2.3).

ZipDepth predicts relative disparity ``d``. The fine-tuned model reads it as metric inverse depth,
``depth = 1 / (scale * d + shift)``: scale and shift are fitted once to the pretrained model on training
frames and then kept fixed, so the network starts close to meters and learns the rest. The network input is
the one of :class:`~blindspot.models.zipdepth.ZipDepth`. The model does not know the focal length, so wider
training images are center cropped to the field of view of our camera.

Shortcuts: batch norm statistics stay frozen (one frame per forward pass), fp32 only, no learning rate
schedule; upgrade when the validation error stops improving.
"""

import json
import math
import time
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from blindspot.core import Intrinsics, Sample
from blindspot.eval.metrics import depth_metrics
from blindspot.models.zipdepth import MIN_DISPARITY, ZipDepth, metric_depth, network_input

MAX_DEPTH = 10.0  # meters; reference pixels beyond this are ignored in loss and validation
HFOV_DEG = 60.0  # horizontal field of view of the camera the model will run on


def crop_to_hfov(
    rgb: np.ndarray, depth: np.ndarray, intrinsics: Intrinsics, hfov_deg: float = HFOV_DEG
) -> tuple[np.ndarray, np.ndarray]:
    """Center crops image and depth to a horizontal field of view, keeping the aspect ratio.

    Args:
        rgb: Image, RGB uint8, shape (H, W, 3).
        depth: Reference depth in meters, shape (H, W).
        intrinsics: Camera parameters of ``rgb`` in pixels.
        hfov_deg: Target horizontal field of view in degrees.

    Returns:
        (rgb, depth); unchanged if the image is not wider than the target.
    """
    h, w = depth.shape
    new_w = int(round(2 * intrinsics.fx * math.tan(math.radians(hfov_deg) / 2)))
    if new_w >= w:
        return rgb, depth
    new_h = int(round(h * new_w / w))
    top, left = (h - new_h) // 2, (w - new_w) // 2
    window = np.s_[top : top + new_h, left : left + new_w]
    return rgb[window], depth[window]


def augment(rgb: np.ndarray, depth: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Flips image and depth horizontally (50 %) and changes brightness and contrast a little.

    Args:
        rgb: Image, RGB uint8, shape (H, W, 3).
        depth: Reference depth in meters, shape (H, W).
        rng: Random generator.

    Returns:
        (rgb, depth) with the same shapes; depth is only flipped, never changed.
    """
    if rng.random() < 0.5:
        rgb, depth = rgb[:, ::-1], depth[:, ::-1]
    contrast, brightness = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
    out = np.clip(rgb.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out), np.ascontiguousarray(depth)


def depth_loss(pred, gt, max_depth: float = MAX_DEPTH):
    """Computes AbsRel plus the mean absolute log error over the valid reference pixels.

    AbsRel pushes the absolute scale, the log term keeps near and far pixels balanced.

    Args:
        pred: Predicted depth in meters, ``torch.Tensor`` of any shape.
        gt: Reference depth in meters, same shape; NaN, <= 0 or beyond ``max_depth`` is ignored.
        max_depth: Largest reference depth that counts, in meters.

    Returns:
        Scalar loss tensor (0 with gradient if no pixel is valid).
    """
    import torch

    valid = torch.isfinite(gt) & (gt > 0) & (gt <= max_depth)
    if not valid.any():
        return pred.sum() * 0.0
    p, g = pred[valid].clamp(min=1e-3), gt[valid]
    return ((p - g).abs() / g).mean() + (torch.log(p) - torch.log(g)).abs().mean()


def fit_scale_shift(disparity: np.ndarray, depth: np.ndarray) -> tuple[float, float]:
    """Fits ``1 / depth = scale * disparity + shift`` by least squares, with shift >= 0.

    Args:
        disparity: Relative disparity values (any shape).
        depth: Reference depth in meters of the same pixels.

    Returns:
        (scale, shift); a negative shift is replaced by 0, so the inverse depth stays positive.

    Raises:
        ValueError: If the fit has no positive scale.
    """
    x, y = np.asarray(disparity, np.float64).ravel(), 1.0 / np.asarray(depth, np.float64).ravel()
    scale, shift = np.polyfit(x, y, 1)
    if shift < 0:
        scale, shift = float(x @ y / (x @ x)), 0.0
    if not scale > 0:
        raise ValueError("Disparity and reference depth do not correlate; cannot initialize the scale")
    return float(scale), float(shift)


def _initial_scale(model, samples: Sequence[Sample], input_size: int, hfov_deg: float, device: str):
    """Fits scale and shift of the pretrained model on a few training frames."""
    import torch

    disparities, depths = [], []
    with torch.no_grad():
        for s in samples:
            rgb, depth = crop_to_hfov(s.rgb, s.depth, s.intrinsics, hfov_deg)
            d = model(network_input(rgb, input_size, device))[0, 0].cpu().numpy()
            gt = cv2.resize(depth, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
            valid = np.isfinite(gt) & (gt > 0) & (gt <= MAX_DEPTH)
            disparities.append(d[valid][::50])
            depths.append(gt[valid][::50])
    return fit_scale_shift(np.concatenate(disparities), np.concatenate(depths))


def evaluate(
    model,
    samples: Sequence[Sample],
    scale: float,
    shift: float,
    input_size: int,
    hfov_deg: float,
    device: str,
) -> dict:
    """Scores raw metric predictions on samples (no alignment), averaged over frames.

    Args:
        model: ZipDepth network (not fused).
        samples: Frames with reference depth.
        scale: Factor from network output to inverse depth (1/m).
        shift: Offset of the inverse depth (1/m).
        input_size: Shorter side of the network input in pixels.
        hfov_deg: Field of view the frames are cropped to, in degrees.
        device: "cuda", "mps" or "cpu".

    Returns:
        Dict with ``abs_rel``, ``rmse`` (meters) and ``delta1`` (frame averages up to ``MAX_DEPTH``).
    """
    import torch

    rows = []
    with torch.no_grad():
        for s in samples:
            rgb, depth = crop_to_hfov(s.rgb, s.depth, s.intrinsics, hfov_deg)
            d = model(network_input(rgb, input_size, device))
            d = torch.nn.functional.interpolate(d, depth.shape, mode="bilinear", align_corners=True)
            m = depth_metrics(metric_depth(d[0, 0], scale, shift).cpu().numpy(), depth, MAX_DEPTH)
            if m["n_pixels"]:
                rows.append(m)
    return {
        k: float(np.mean([r[k] for r in rows])) if rows else float("nan")
        for k in ("abs_rel", "rmse", "delta1")
    }


def fine_tune(
    train: Sequence[Sample],
    val: Sequence[Sample],
    out_path: Path,
    steps: int = 2000,
    batch_size: int = 8,
    lr: float = 1e-5,
    head_lr_factor: float = 10.0,
    freeze_encoder: bool = False,
    eval_every: int = 200,
    hfov_deg: float = HFOV_DEG,
    input_size: int = 384,
    device: str = "auto",
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    """Fine-tunes ZipDepth and saves the checkpoint with the best validation AbsRel.

    Args:
        train: Training frames with reference depth.
        val: Validation frames (separate sessions or recordings); if empty, the last step is saved.
        out_path: Checkpoint file; the training log is written next to it as ``<name>.json``.
        steps: Number of optimizer steps.
        batch_size: Frames per step (gradients are accumulated frame by frame).
        lr: Learning rate of the encoder; the decoder uses ``lr * head_lr_factor``.
        head_lr_factor: Learning rate factor of the decoder.
        freeze_encoder: Train only the decoder.
        eval_every: Validate every n steps.
        hfov_deg: Field of view the frames are cropped to, in degrees.
        input_size: Shorter side of the network input in pixels.
        device: "auto", "cuda", "mps" or "cpu".
        seed: Seed for sampling and augmentation.
        log: Called with one line of progress text.

    Returns:
        Dict with the configuration, the initial scale, the validation history and the best step.

    Raises:
        ValueError: If there are no training frames.
    """
    import torch

    from blindspot.device import select_device
    from blindspot.models import registry

    if not train:
        raise ValueError("No training frames")
    device = select_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    wrapper = ZipDepth(registry.info("zipdepth"), input_size=input_size)
    wrapper.load(device, fuse=False)
    model = wrapper.module  # eval mode: batch norm statistics stay as pretrained

    init = rng.choice(len(train), min(64, len(train)), replace=False)
    scale, shift = _initial_scale(model, [train[i] for i in init], input_size, hfov_deg, device)

    if freeze_encoder:
        model.encoder.requires_grad_(False)
    groups = [{"params": model.decoder.parameters(), "lr": lr * head_lr_factor}]
    if not freeze_encoder:
        groups.append({"params": model.encoder.parameters(), "lr": lr})
    opt = torch.optim.AdamW(groups)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    score = (scale, shift, input_size, hfov_deg, device)
    before = evaluate(model, val, *score) if val else {}
    log(f"{len(train)} train, {len(val)} val frames; scale {scale:.4g}, shift {shift:.4g}; before: {before}")
    history, best, best_step, t0 = [], float("inf"), 0, time.time()

    for step in range(1, steps + 1):
        loss_sum = 0.0
        n = min(batch_size, len(train))
        for i in rng.choice(len(train), n, replace=False):
            s = train[i]
            rgb, depth = crop_to_hfov(s.rgb, s.depth, s.intrinsics, hfov_deg)
            rgb, depth = augment(rgb, depth, rng)
            d = model(network_input(rgb, input_size, device))[0, 0]
            gt = cv2.resize(depth, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
            loss = depth_loss(metric_depth(d, scale, shift), torch.from_numpy(gt).to(device)) / n
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        if step % eval_every == 0 or step == steps:
            m = evaluate(model, val, *score) if val else {}
            history.append({"step": step, "train_loss": loss_sum, **m})
            log(f"step {step}: loss {loss_sum:.3f}, val {m}, {(time.time() - t0) / step:.2f} s/step")
            if not val or m["abs_rel"] < best:
                best, best_step = m.get("abs_rel", best), step
                torch.save(
                    {"model_state_dict": model.state_dict(), "metric_scale": scale, "metric_shift": shift},
                    out_path,
                )
    result = {
        "model": "zipdepth",
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "head_lr_factor": head_lr_factor,
        "freeze_encoder": freeze_encoder,
        "hfov_deg": hfov_deg,
        "input_size": input_size,
        "min_disparity": MIN_DISPARITY,
        "metric_scale": scale,
        "metric_shift": shift,
        "seed": seed,
        "n_train": len(train),
        "n_val": len(val),
        "before": before,
        "best_step": best_step,
        "history": history,
    }
    out_path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    return result
