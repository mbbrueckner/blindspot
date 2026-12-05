"""Fine-tuning helpers: crop, augmentation, scale fit, loss, checkpoint registration (no weights)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from blindspot.core import Intrinsics
from blindspot.models import registry
from blindspot.train.finetune import augment, crop_to_hfov, fit_scale_shift


def test_crop_to_hfov_narrows_wide_images_only():
    rgb, depth = np.zeros((90, 160, 3), np.uint8), np.ones((90, 160), np.float32)
    wide = Intrinsics(80.0, 80.0, 80.0, 45.0)  # 90 degrees
    out_rgb, out_depth = crop_to_hfov(rgb, depth, wide, 60.0)
    assert out_depth.shape == (52, 92) and out_rgb.shape == (52, 92, 3)
    narrow = Intrinsics(200.0, 200.0, 80.0, 45.0)  # 44 degrees
    assert crop_to_hfov(rgb, depth, narrow, 60.0)[1].shape == (90, 160)


def test_fit_scale_shift_recovers_the_line_and_keeps_the_shift_positive():
    d = np.linspace(1, 10, 50)
    assert fit_scale_shift(d, 1 / (0.2 * d + 0.1)) == pytest.approx((0.2, 0.1))
    scale, shift = fit_scale_shift(d, 1 / (0.2 * d - 0.1))
    assert scale > 0 and shift == 0.0
    with pytest.raises(ValueError):
        fit_scale_shift(d, d)  # inverse depth falls with disparity


def test_augment_flips_image_and_depth_together_and_keeps_depth_values():
    cols = np.arange(60, 140, dtype=np.uint8)
    rgb = np.tile(cols[None, :, None], (4, 1, 3))
    depth = np.tile(cols.astype(np.float32)[None, :], (4, 1))
    flipped = set()
    for seed in range(20):
        out_rgb, out_depth = augment(rgb, depth, np.random.default_rng(seed))
        image_flipped = out_rgb[0, 0, 0] > out_rgb[0, -1, 0]  # brightness and contrast keep the order
        depth_flipped = out_depth[0, 0] > out_depth[0, -1]
        assert image_flipped == depth_flipped
        assert sorted(out_depth[0]) == sorted(depth[0])
        assert out_rgb.shape == rgb.shape and out_rgb.dtype == np.uint8
        flipped.add(depth_flipped)
    assert flipped == {True, False}


def test_depth_loss_ignores_invalid_pixels_and_is_zero_for_a_perfect_prediction():
    torch = pytest.importorskip("torch")
    from blindspot.train.finetune import depth_loss

    gt = torch.tensor([[2.0, float("nan"), 0.0, 50.0], [4.0, 1.0, 3.0, 5.0]])
    assert depth_loss(gt.clone(), gt).item() == pytest.approx(0.0)
    pred = torch.full_like(gt, 9.0)
    assert depth_loss(pred, gt).item() > 0
    # NaN, zero and far pixels must not change the loss
    pred2 = pred.clone()
    pred2[0, 1], pred2[0, 2], pred2[0, 3] = 0.5, 0.5, 0.5
    assert depth_loss(pred2, gt).item() == pytest.approx(depth_loss(pred, gt).item())
    empty = torch.full((2, 2), float("nan"))
    assert depth_loss(torch.ones(2, 2, requires_grad=True), empty).item() == 0.0


def test_register_checkpoint(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        registry.register_checkpoint("ft_test", tmp_path / "missing.pt")
    checkpoint = tmp_path / "a.pt"
    checkpoint.touch()
    registry.register_checkpoint("ft_test", checkpoint)
    try:
        info = registry.info("ft_test")
        assert info.kind == "metric" and info.source == str(checkpoint)
        with pytest.raises(ValueError):
            registry.register_checkpoint("ft_test", checkpoint)
    finally:
        registry.unregister("ft_test")


def test_run_eval_rejects_a_malformed_finetuned_argument():
    spec = importlib.util.spec_from_file_location(
        "run_eval", Path(__file__).parent.parent / "scripts" / "run_eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit):
        module.main(["--finetuned", "no-equals-sign"])
