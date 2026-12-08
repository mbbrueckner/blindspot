"""Fine-tunes ZipDepth to metric depth on frames with reference depth (WP 2.3).

ZipDepth predicts relative disparity ``d``. The fine-tuned model reads it as metric inverse depth,
``depth = 1 / (scale * d + shift)``: scale and shift are fitted once to the pretrained model on training
frames and then kept fixed, so the network starts close to meters and learns the rest. The network input is
the one of :class:`~blindspot.models.zipdepth.ZipDepth`. The network does not know the focal length, so it
predicts depth for a canonical camera, which is rescaled with the intrinsics of each frame
(:func:`~blindspot.models.zipdepth.focal_ratio`); cameras with different fields of view can be mixed.

The checkpoint is chosen by the validation AbsRel averaged over datasets (SANPO, iPhone), so the many
synthetic frames do not outvote our recordings. All scores are raw metric depth, never aligned to the
reference.

Shortcuts: batch norm statistics stay frozen (one frame per forward pass), fp32 only.
"""

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

import cv2
import numpy as np

from blindspot.core import Sample
from blindspot.eval.metrics import depth_metrics
from blindspot.models.zipdepth import (
    CANONICAL_FOCAL,
    MIN_DISPARITY,
    ZipDepth,
    focal_ratio,
    metric_depth,
    network_input,
)

if TYPE_CHECKING:
    import torch
    from torch import nn

MAX_DEPTH = 10.0  # meters; reference pixels beyond this are ignored in loss and validation
NEAR_DEPTH = 2.0  # meters; the range that matters for warnings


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


def depth_loss(
    pred: "torch.Tensor",
    gt: "torch.Tensor",
    max_depth: float = MAX_DEPTH,
    near_weight: float = 1.0,
    grad_weight: float = 0.0,
) -> "torch.Tensor":
    """Computes AbsRel plus the mean absolute log error over the valid reference pixels.

    AbsRel pushes the absolute scale, the log term keeps near and far pixels balanced.

    Args:
        pred: Predicted depth in meters, ``torch.Tensor`` of any shape.
        gt: Reference depth in meters, same shape; NaN, <= 0 or beyond ``max_depth`` is ignored.
        max_depth: Largest reference depth that counts, in meters.
        near_weight: Weight of pixels closer than ``NEAR_DEPTH`` relative to the others.
        grad_weight: Weight of the gradient term (differences of the log error between neighboring pixels,
            steps of 1 and 4 pixels), which sharpens edges; needs 2D inputs.

    Returns:
        Scalar loss tensor (0 with gradient if no pixel is valid).
    """
    import torch

    valid = torch.isfinite(gt) & (gt > 0) & (gt <= max_depth)
    if not valid.any():
        return pred.sum() * 0.0
    p, g = pred[valid].clamp(min=1e-3), gt[valid]
    error = (p - g).abs() / g + (torch.log(p) - torch.log(g)).abs()
    weight = 1.0 + (near_weight - 1.0) * (g < NEAR_DEPTH)
    loss = (error * weight).sum() / weight.sum()
    if grad_weight:
        diff = torch.log(pred.clamp(min=1e-3)) - torch.log(torch.where(valid, gt, torch.ones_like(gt)))
        for step in (1, 4):
            for dim in (0, 1):
                n = diff.shape[dim] - step
                both = valid.narrow(dim, 0, n) & valid.narrow(dim, step, n)
                if both.any():
                    jump = diff.narrow(dim, step, n) - diff.narrow(dim, 0, n)
                    loss = loss + grad_weight * jump[both].abs().mean()
    return loss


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


def _initial_scale(model, samples: Sequence[Sample], input_size: int, device: str):
    """Fits scale and shift of the pretrained model on a few training frames."""
    import torch

    disparities, depths = [], []
    with torch.no_grad():
        for s in samples:
            d = model(network_input(s.rgb, input_size, device))[0, 0].cpu().numpy()
            gt = cv2.resize(s.depth, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
            valid = np.isfinite(gt) & (gt > 0) & (gt <= MAX_DEPTH)
            disparities.append(d[valid][::50])
            ratio = focal_ratio(s.intrinsics, s.depth.shape, input_size, CANONICAL_FOCAL)
            depths.append(gt[valid][::50] / ratio)  # depth in the canonical camera
    return fit_scale_shift(np.concatenate(disparities), np.concatenate(depths))


def evaluate(
    model: "nn.Module",
    samples: Sequence[Sample],
    scale: float,
    shift: float,
    input_size: int,
    device: str,
) -> dict:
    """Scores raw metric predictions on samples (no alignment), averaged over frames.

    Args:
        model: ZipDepth network (not fused).
        samples: Frames with reference depth.
        scale: Factor from network output to inverse depth (1/m).
        shift: Offset of the inverse depth (1/m).
        input_size: Shorter side of the network input in pixels.
        device: "cuda", "mps" or "cpu".

    Returns:
        Dict with ``abs_rel``, ``rmse`` (meters) and ``delta1`` (frame averages up to ``MAX_DEPTH``).
    """
    import torch

    rows = []
    with torch.no_grad():
        for s in samples:
            d = model(network_input(s.rgb, input_size, device))
            d = torch.nn.functional.interpolate(d, s.depth.shape, mode="bilinear", align_corners=True)
            ratio = focal_ratio(s.intrinsics, s.depth.shape, input_size, CANONICAL_FOCAL)
            m = depth_metrics(metric_depth(d[0, 0], scale, shift, ratio).cpu().numpy(), s.depth, MAX_DEPTH)
            if m["n_pixels"]:
                rows.append(m)
    return {
        k: float(np.mean([r[k] for r in rows])) if rows else float("nan")
        for k in ("abs_rel", "rmse", "delta1")
    }


def evaluate_by_dataset(model: "nn.Module", samples: Sequence[Sample], *score) -> dict:
    """Scores samples per ``dataset`` tag, over all depths and up to ``NEAR_DEPTH``.

    Args:
        model: ZipDepth network (not fused).
        samples: Frames with reference depth.
        *score: ``scale, shift, input_size, device`` as in :func:`evaluate`.

    Returns:
        Dict dataset -> metrics of :func:`evaluate`, plus ``near_abs_rel`` and ``near_delta1``.
    """
    groups: dict[str, list[Sample]] = {}
    for s in samples:
        groups.setdefault(s.tags.get("dataset", "?"), []).append(s)
    out = {}
    for name, group in groups.items():
        near = [replace(s, depth=np.where(s.depth <= NEAR_DEPTH, s.depth, np.nan)) for s in group]
        m = evaluate(model, near, *score)
        out[name] = evaluate(model, group, *score) | {
            "near_abs_rel": m["abs_rel"],
            "near_delta1": m["delta1"],
        }
    return out


def sample_weights(train: Sequence[Sample], iphone_share: float | None) -> np.ndarray | None:
    """Computes sampling probabilities so that our recordings make up ``iphone_share`` of the batches.

    Args:
        train: Training frames.
        iphone_share: Wanted share of iPhone frames in [0, 1]; ``None`` samples uniformly.

    Returns:
        Probabilities per frame, or ``None`` for uniform sampling.
    """
    if iphone_share is None:
        return None
    own = np.array([s.tags.get("dataset") == "iphone" for s in train])
    if not own.any() or own.all():
        return None
    return np.where(own, iphone_share / own.sum(), (1 - iphone_share) / (~own).sum())


def lr_factor(step: int, steps: int, warmup: int, cosine: bool) -> float:
    """Computes the learning rate factor of a step: linear warm-up, then constant or cosine decay to 0.

    Args:
        step: Step counted from 0.
        steps: Total number of steps.
        warmup: Steps of the warm-up.
        cosine: Decay with a cosine after the warm-up.

    Returns:
        Factor in [0, 1] on the base learning rate.
    """
    if step < warmup:
        return (step + 1) / warmup
    if not cosine:
        return 1.0
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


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
    input_size: int = 384,
    device: str = "auto",
    seed: int = 0,
    log: Callable[[str], None] = print,
    cosine: bool = False,
    iphone_share: float | None = None,
    near_weight: float = 1.0,
    grad_weight: float = 0.0,
    warmup: int = 0,
    grad_synthetic_only: bool = False,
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
        input_size: Shorter side of the network input in pixels.
        device: "auto", "cuda", "mps" or "cpu".
        seed: Seed for sampling and augmentation.
        log: Called with one line of progress text.
        cosine: Decay the learning rates to 0 over the run (cosine).
        iphone_share: Share of our recordings in each batch, ``None`` samples uniformly.
        near_weight: See :func:`depth_loss`.
        grad_weight: See :func:`depth_loss`.
        warmup: Steps of linear learning rate warm-up.
        grad_synthetic_only: Apply the gradient term only to frames tagged ``synthetic``, whose depth is
            dense and exact; sparse LiDAR and stereo depth have noisy edges.

    Returns:
        Dict with the configuration, the initial scale, the validation history and the best step.

    Raises:
        ValueError: If there are no training frames.
        RuntimeError: If the validation never gave a finite score (diverged), so no checkpoint was written.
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
    scale, shift = _initial_scale(model, [train[i] for i in init], input_size, device)

    if freeze_encoder:
        model.encoder.requires_grad_(False)
    groups = [{"params": model.decoder.parameters(), "lr": lr * head_lr_factor}]
    if not freeze_encoder:
        groups.append({"params": model.encoder.parameters(), "lr": lr})
    opt = torch.optim.AdamW(groups)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_factor(i, steps, warmup, cosine))
    probs = sample_weights(train, iphone_share)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    score = (scale, shift, input_size, device)
    before = evaluate_by_dataset(model, val, *score)
    log(f"{len(train)} train, {len(val)} val frames; scale {scale:.4g}, shift {shift:.4g}; before: {before}")
    history, best, best_step, t0 = [], float("inf"), 0, time.time()

    for step in range(1, steps + 1):
        loss_sum = 0.0
        n = min(batch_size, len(train))
        for i in rng.choice(len(train), n, replace=False, p=probs):
            s = train[i]
            rgb, depth = augment(s.rgb, s.depth, rng)
            d = model(network_input(rgb, input_size, device))[0, 0]
            gt = cv2.resize(depth, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
            ratio = focal_ratio(s.intrinsics, s.depth.shape, input_size, CANONICAL_FOCAL)
            pred = metric_depth(d, scale, shift, ratio)
            target = torch.from_numpy(gt).to(device)
            edges = grad_weight if not grad_synthetic_only or s.tags.get("synthetic") else 0.0
            loss = depth_loss(pred, target, near_weight=near_weight, grad_weight=edges) / n
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        schedule.step()
        if step % eval_every == 0 or step == steps:
            m = evaluate_by_dataset(model, val, *score)
            mean = float(np.mean([g["abs_rel"] for g in m.values()])) if m else float("nan")
            history.append({"step": step, "train_loss": loss_sum, "abs_rel": mean, "val": m})
            log(f"step {step}: loss {loss_sum:.3f}, val {m}, {(time.time() - t0) / step:.2f} s/step")
            if not val or mean < best:
                best, best_step = (mean if val else best), step
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "metric_scale": scale,
                        "metric_shift": shift,
                        "canonical_focal": CANONICAL_FOCAL,
                    },
                    out_path,
                )
    result = {
        "model": "zipdepth",
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "head_lr_factor": head_lr_factor,
        "freeze_encoder": freeze_encoder,
        "cosine": cosine,
        "iphone_share": iphone_share,
        "near_weight": near_weight,
        "grad_weight": grad_weight,
        "warmup": warmup,
        "grad_synthetic_only": grad_synthetic_only,
        "canonical_focal": CANONICAL_FOCAL,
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
    if not best_step:
        raise RuntimeError(
            f"Validation never gave a finite score, {out_path} was not written (see the .json)"
        )
    return result
