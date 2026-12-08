"""ZipDepth (ECCV 2026, lightweight, relative disparity), from the official GitHub repository."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from blindspot.core import Intrinsics
from blindspot.models.base import DepthModel, ModelInfo, disparity_to_pseudo_depth
from blindspot.models.registry import weights_dir

if TYPE_CHECKING:
    import torch

MIN_DISPARITY = 0.01  # 1/m, in the canonical camera of fine-tuned checkpoints
CANONICAL_FOCAL = 400.0  # pixels at network resolution, see focal_ratio
COMMIT = "91f3fd21e131641f51e8d35736d1958350180e3a"
CHECKPOINT_URL = f"https://github.com/fabiotosi92/ZipDepth/raw/{COMMIT}/checkpoints/zipdepth_base.pth"


def network_input(rgb: np.ndarray, input_size: int, device: str) -> "torch.Tensor":
    """Resizes an image to the network input of ``zipdepth.inference.predictor``.

    Args:
        rgb: Image, RGB uint8, shape (H, W, 3).
        input_size: Shorter side of the network input in pixels; both sides become multiples of 32.
        device: Torch device.

    Returns:
        Tensor of shape (1, 3, h, w) with values in [0, 1].
    """
    import cv2
    import torch

    h, w = rgb.shape[:2]
    scale = input_size / min(h, w)
    new_h, new_w = (max(32, int(round(v * scale / 32)) * 32) for v in (h, w))
    x = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(x).to(device).permute(2, 0, 1)[None].float() / 255.0


def focal_ratio(intrinsics: Intrinsics, hw: tuple[int, int], input_size: int, canonical: float) -> float:
    """Computes the focal length at network resolution relative to the canonical one.

    Args:
        intrinsics: Camera parameters of the image in pixels.
        hw: Image size (H, W) in pixels.
        input_size: Shorter side of the network input in pixels.
        canonical: Canonical focal length in pixels at network resolution.

    Returns:
        Factor from canonical depth to depth of this camera.
    """
    return intrinsics.fx * input_size / min(hw) / canonical


def metric_depth(disparity: "torch.Tensor", scale: float, shift: float, ratio: float) -> "torch.Tensor":
    """Converts the output of a fine-tuned checkpoint to depth in meters.

    The network predicts for a canonical camera; ``ratio`` (see :func:`focal_ratio`) rescales to ours.

    Args:
        disparity: Network output, any shape.
        scale: Factor from network output to inverse depth in the canonical camera (1/m).
        shift: Offset of that inverse depth (1/m).
        ratio: Factor from canonical depth to depth of this camera.

    Returns:
        Depth in meters, same shape.
    """
    return ratio / (scale * disparity + shift).clamp(min=MIN_DISPARITY)


class ZipDepth(DepthModel):
    """ZipDepth base model with the preprocessing of ``zipdepth.inference.predictor``.

    The image is resized so its shorter side is ``input_size`` (both sides multiples of 32) and scaled to
    [0, 1]; the network normalizes internally. Reparameterizable blocks are fused for inference.

    Args:
        info: Static model description.
        input_size: Shorter side of the network input in pixels (official default 384).
        checkpoint: Fine-tuned checkpoint (``scripts/finetune.py``) that predicts meters; ``None`` uses
            the pretrained relative model.
    """

    def __init__(self, info: ModelInfo, input_size: int = 384, checkpoint: str | None = None) -> None:
        """Stores the configuration; weights are loaded in :meth:`load`."""
        super().__init__(info)
        self.input_size = input_size
        self.checkpoint = checkpoint
        self.metric = None  # (scale, shift, canonical focal) of a fine-tuned checkpoint

    def load(self, device: str, fuse: bool = True) -> None:
        """Downloads the checkpoint once (pinned commit), builds, loads and fuses the model.

        Args:
            device: Torch device.
            fuse: Fuse the reparameterizable blocks; ``False`` keeps them separate for training.

        Raises:
            RuntimeError: If the checkpoint does not fit the architecture (missing weights).
        """
        import torch
        from zipdepth.model.architecture import create_model
        from zipdepth.utils.model_utils import strip_state_dict_prefixes

        self.device = device
        path = Path(self.checkpoint) if self.checkpoint else weights_dir() / "zipdepth_base.pth"
        if not self.checkpoint and not path.is_file():
            torch.hub.download_url_to_file(CHECKPOINT_URL, str(path))
        model = create_model(variant="base", upsample_unfold=True)
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = strip_state_dict_prefixes(state.get("model_state_dict", state))
        missing, _ = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"ZipDepth checkpoint is missing {len(missing)} weights, e.g. {missing[:3]}")
        if self.checkpoint:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.metric = (saved["metric_scale"], saved["metric_shift"], saved["canonical_focal"])
        self.module = model.to(device).eval()
        if fuse:
            self.module.fuse_for_inference()

    def predict(self, rgb: np.ndarray, intrinsics: Intrinsics) -> np.ndarray:
        """Predicts pseudo-depth (pretrained) or meters (fine-tuned) at the input resolution."""
        import torch
        import torch.nn.functional as F

        h, w = rgb.shape[:2]
        x = network_input(rgb, self.input_size, self.device)
        with torch.inference_mode():
            disp = self.module(x)
            disp = disp.reshape(1, 1, *disp.shape[-2:])
            disp = F.interpolate(disp, (h, w), mode="bilinear", align_corners=True)[0, 0].float()
        if self.metric:
            scale, shift, canonical = self.metric
            ratio = focal_ratio(intrinsics, (h, w), self.input_size, canonical)
            return metric_depth(disp, scale, shift, ratio).cpu().numpy()
        return disparity_to_pseudo_depth(disp.cpu().numpy())
