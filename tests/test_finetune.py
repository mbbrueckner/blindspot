"""Fine-tuning helpers: focal length, augmentation, scale fit, loss, checkpoint registration (no weights)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from blindspot.core import Intrinsics
from blindspot.models import registry
from blindspot.models.zipdepth import focal_ratio
from blindspot.train.finetune import augment, fit_scale_shift, lr_factor, sample_weights


def test_focal_ratio_scales_depth_with_the_focal_length_at_network_resolution():
    k = Intrinsics(600.0, 600.0, 384.0, 288.0)
    assert focal_ratio(k, (576, 768), 384, 400.0) == pytest.approx(1.0)
    # the same camera image at twice the resolution gives the same factor
    k2 = Intrinsics(1200.0, 1200.0, 768.0, 576.0)
    assert focal_ratio(k2, (1152, 1536), 384, 400.0) == pytest.approx(1.0)
    # a longer focal length means the same picture is farther away
    assert focal_ratio(k2, (576, 768), 384, 400.0) == pytest.approx(2.0)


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


def test_depth_loss_near_weight_and_gradient_term():
    torch = pytest.importorskip("torch")
    from blindspot.train.finetune import depth_loss

    gt = torch.full((8, 8), 5.0)
    gt[:, :4] = 1.0
    near_wrong, far_wrong = gt.clone(), gt.clone()
    near_wrong[:, :4] *= 1.5
    far_wrong[:, 4:] *= 1.5
    assert depth_loss(near_wrong, gt, near_weight=3.0) > depth_loss(far_wrong, gt, near_weight=3.0)
    # a constant factor has no edges, so the gradient term adds nothing
    assert depth_loss(gt * 2, gt, grad_weight=1.0).item() == pytest.approx(depth_loss(gt * 2, gt).item())
    assert depth_loss(near_wrong, gt, grad_weight=1.0) > depth_loss(near_wrong, gt)


def load_finetune_script():
    spec = importlib.util.spec_from_file_location(
        "finetune_script", Path(__file__).parent.parent / "scripts" / "finetune.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_test_data_is_kept_out_of_training(tmp_path: Path):
    script = load_finetune_script()
    frames = [SimpleNamespace(tags={"split": split}) for split in ("train", "test")]
    assert script.own_training_frames(frames) == frames[:1]
    with pytest.raises(ValueError, match="recordings.csv"):
        script.own_training_frames([SimpleNamespace(tags={})])  # no manifest, no split tag
    (tmp_path / "x_test.txt").write_text("# comment\nheld_out\n")
    script.reject_test_sessions([SimpleNamespace(tags={"session": "other"}), frames[0]], tmp_path)
    with pytest.raises(ValueError, match="held_out"):
        script.reject_test_sessions([SimpleNamespace(tags={"session": "held_out"})], tmp_path)
    with pytest.raises(ValueError, match="No .*_test.txt"):
        script.reject_test_sessions(frames, tmp_path / "empty")


def test_recordings_are_split_in_time_and_own_frames_get_their_share():
    script = load_finetune_script()
    frames = [
        SimpleNamespace(tags={"dataset": "iphone", "recording": r}, i=i) for r in "ab" for i in range(10)
    ]
    train, val = script.split_recordings(frames, 0.2)
    assert [f.i for f in val] == [8, 9, 8, 9] and len(train) == 16
    mixed = train + [SimpleNamespace(tags={"dataset": "sanpo"})] * 84
    probs = sample_weights(mixed, 0.5)
    assert probs[:16].sum() == pytest.approx(0.5) and probs.sum() == pytest.approx(1.0)
    assert sample_weights(mixed, None) is None


def test_canonical_target_marks_invalid_pixels_and_removes_the_focal_length():
    from blindspot.train.upstream import canonical_target

    depth = np.array([[2.0, np.nan], [0.0, 20.0]], dtype=np.float32)
    sample = SimpleNamespace(depth=depth, intrinsics=Intrinsics(2.0 * 400 * 2 / 384, 1.0, 1.0, 1.0))
    target = canonical_target(sample, 384)
    assert target[0, 0] == pytest.approx(1.0)  # focal ratio 2
    assert target[0, 1] == target[1, 0] == target[1, 1] == 0.0


def test_lr_factor_warms_up_then_stays_or_decays():
    assert [lr_factor(i, 10, 4, False) for i in (0, 3, 9)] == [0.25, 1.0, 1.0]
    assert lr_factor(4, 10, 4, True) == pytest.approx(1.0)
    assert lr_factor(7, 10, 4, True) == pytest.approx(0.5)
    assert lr_factor(0, 10, 0, True) == pytest.approx(1.0)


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
