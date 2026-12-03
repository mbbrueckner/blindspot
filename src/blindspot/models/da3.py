"""Depth Anything 3 Metric (ByteDance Seed). Separate env (needs Python <= 3.13, numpy < 2, xformers).

Install: see docs/models.md (``da3`` environment).
"""

import numpy as np

from blindspot.core import Intrinsics
from blindspot.models.base import DepthModel, ModelInfo, resize_depth

CANONICAL_FOCAL = 300.0


class DA3Metric(DepthModel):
    """Depth Anything 3 Metric via its ``DepthAnything3.inference`` API.

    The model predicts depth for a canonical focal length of 300 px at the network input resolution:
    ``depth_m = focal_input * output / 300`` with ``focal_input`` the mean of fx and fy scaled to the
    processed image.

    Args:
        info: Static model description.
        model_id: Hugging Face model ID.
        process_res: Network input resolution (long side), official default 504.
    """

    def __init__(self, info: ModelInfo, model_id: str, process_res: int = 504) -> None:
        """Stores the configuration; weights are loaded in :meth:`load`."""
        super().__init__(info)
        self.model_id = model_id
        self.process_res = process_res

    def load(self, device: str) -> None:
        """Downloads (once) and loads the model."""
        from depth_anything_3.api import DepthAnything3

        self.device = device
        self.module = DepthAnything3.from_pretrained(self.model_id).to(device).eval()

    def predict(self, rgb: np.ndarray, intrinsics: Intrinsics) -> np.ndarray:
        """Predicts metric depth in meters at the input resolution."""
        h, w = rgb.shape[:2]
        pred = self.module.inference([rgb], process_res=self.process_res)
        depth = np.asarray(pred.depth[0], dtype=np.float32)
        ph, pw = depth.shape
        focal = 0.5 * (intrinsics.fx * pw / w + intrinsics.fy * ph / h)
        return resize_depth(depth * focal / CANONICAL_FOCAL, (h, w))
