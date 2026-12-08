"""Metric fine-tuning of ZipDepth with the authors' own training code, as a check on ours (WP 2.3).

Used unchanged from the ``zipdepth`` package: ``ZipDepthTrainer`` (mixed precision, gradient clipping,
batch norm in training mode), the training augmentation (crops or squashing to 384x384, flip, channel
shuffle, gray) and the multi-scale gradient matching of its loss. As in ``scripts/train.py``: AdamW with
weight decay 0.05 and a OneCycle schedule.

The one necessary change is the loss: the original normalizes scale and shift away, so no network can learn
meters with it. It is replaced by our metric loss plus the original gradient matching on log depth.
Needs two packages of the original code: ``uv run --with albumentations --with PyTurboJPEG ...``.
"""

import json
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from blindspot.core import Sample
from blindspot.models.zipdepth import CANONICAL_FOCAL, MIN_DISPARITY, ZipDepth, focal_ratio
from blindspot.train.finetune import MAX_DEPTH, _initial_scale, depth_loss, evaluate_by_dataset

GRAD_WEIGHT = 2.0  # alpha_grad of the original configuration


def canonical_target(sample: Sample, input_size: int) -> np.ndarray:
    """Converts the reference depth to the canonical camera, with 0 for pixels that must not count.

    Args:
        sample: Frame with reference depth in meters.
        input_size: Shorter side of the network input in pixels.

    Returns:
        float32 depth in canonical meters, shape (H, W); invalid or beyond ``MAX_DEPTH`` is 0.
    """
    depth = sample.depth
    valid = np.isfinite(depth) & (depth > 0) & (depth <= MAX_DEPTH)
    ratio = focal_ratio(sample.intrinsics, depth.shape, input_size, CANONICAL_FOCAL)
    return np.where(valid, depth / ratio, 0.0).astype(np.float32)


class _Frames:
    """Dataset in the format ``ZipDepthTrainer`` reads: uint8 image and depth times 256."""

    def __init__(self, samples: Sequence[Sample], input_size: int, transform) -> None:
        self.samples, self.input_size, self.transform = samples, input_size, transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        import torch

        s = self.samples[i]
        target = canonical_target(s, self.input_size)
        target = cv2.resize(target, (s.rgb.shape[1], s.rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        image, target = self.transform(s.rgb, target)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1),
            "depth": torch.from_numpy(np.ascontiguousarray(target) * 256.0),
        }


def _metric_criterion(scale: float, shift: float):
    """Builds the loss ``ZipDepthTrainer`` calls with network output and canonical depth."""
    import torch
    from zipdepth.loss.depth_loss import ZipDepthLoss

    original = ZipDepthLoss()

    def criterion(pred, target):
        pred = pred.float().reshape(target.shape)
        depth = 1.0 / (scale * pred + shift).clamp(min=MIN_DISPARITY)
        mask = (target > 0).float()
        gt = torch.where(target > 0, target, torch.ones_like(target))
        edges = original._gradient_loss(torch.log(depth), torch.log(gt), mask)
        metric = depth_loss(depth, target, max_depth=float("inf"))
        # the trainer's progress bar reads the keys of the original loss
        return metric + GRAD_WEIGHT * edges, {"ssi": metric.item(), "grad": edges.item()}

    return criterion


def fine_tune_upstream(
    train: Sequence[Sample],
    val: Sequence[Sample],
    out_path: Path,
    steps: int = 750,
    batch_size: int = 32,
    lr: float = 1e-3,
    input_size: int = 384,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    """Fine-tunes ZipDepth with the original trainer and saves the final model (it has no validation).

    Args:
        train: Training frames with reference depth.
        val: Validation frames, scored once at the end.
        out_path: Checkpoint file; the result is written next to it as ``<name>.json``.
        steps: Optimizer steps.
        batch_size: Images per step.
        lr: Peak learning rate of the OneCycle schedule (original configuration: 1e-3).
        input_size: Side of the square training crops and shorter side at inference, in pixels.
        seed: Seed for sampling and augmentation.
        log: Called with one line of text.

    Returns:
        Dict with the configuration and the validation metrics per dataset.
    """
    import torch
    from torch.utils.data import DataLoader, RandomSampler
    from zipdepth.data.transforms import get_train_transforms
    from zipdepth.training.trainer import ZipDepthTrainer

    from blindspot.models import registry

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    wrapper = ZipDepth(registry.info("zipdepth"), input_size=input_size)
    wrapper.load("cuda", fuse=False)
    model = wrapper.module
    init = rng.choice(len(train), min(64, len(train)), replace=False)
    scale, shift = _initial_scale(model, [train[i] for i in init], input_size, "cuda")

    data = _Frames(train, input_size, get_train_transforms(input_size, input_size))
    # one "epoch" holds all steps, so the trainer writes its own checkpoints only at the end
    sampler = RandomSampler(data, replacement=True, num_samples=steps * batch_size)
    loader = DataLoader(data, batch_size=batch_size, sampler=sampler, num_workers=8, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.05, div_factor=25.0, final_div_factor=1000.0
    )
    trainer = ZipDepthTrainer(model, loader, optimizer, schedule, "cuda")
    trainer.criterion = _metric_criterion(scale, shift)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # a folder of its own: it must not collide with out_path, also without a file extension
    trainer.train(num_epochs=1, save_dir=str(out_path.with_name(f"{out_path.stem}_trainer")))

    model.eval()
    metrics = evaluate_by_dataset(model, val, scale, shift, input_size, "cuda")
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
        "recipe": "upstream trainer, metric loss",
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "n_train": len(train),
        "best_step": steps,
        "history": [
            {
                "step": steps,
                "abs_rel": float(np.mean([m["abs_rel"] for m in metrics.values()])),
                "val": metrics,
            }
        ],
    }
    out_path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    log(f"final val {metrics}")
    return result
