"""Runs the depth model evaluation (WP 2.1) and writes figures and metrics.csv to results/<run-name>/.

Examples::

    uv run python scripts/run_eval.py --preset smoke
    uv run python scripts/run_eval.py --preset full --run-name final_comparison
    uv run python scripts/run_eval.py --preset full --models main --datasets iphone --device cpu

Predictions are cached in results/cache, so a second run with the same models only recomputes metrics
and figures. On Apple Silicon set ``PYTORCH_ENABLE_MPS_FALLBACK=1``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from blindspot.alerts import CorridorConfig  # noqa: E402
from blindspot.device import DEVICES  # noqa: E402
from blindspot.eval.pipeline import PRESETS, make_config, run  # noqa: E402
from blindspot.models import registry  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    """Parses the arguments and runs the evaluation.

    Args:
        argv: Command line arguments; ``None`` uses ``sys.argv``.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", choices=list(PRESETS), default="smoke")
    ap.add_argument("--run-name", help="output folder below results/ (default: <preset>_<date>)")
    ap.add_argument(
        "--models", help=f"models and groups, comma-separated; groups: {', '.join(registry.GROUPS)}"
    )
    ap.add_argument(
        "--finetuned",
        action="append",
        metavar="NAME=FILE",
        help="register a fine-tuned checkpoint (scripts/finetune.py) under NAME, then list NAME in --models; "
        "use a new NAME per training run (predictions are cached by name)",
    )
    ap.add_argument("--datasets", help="comma-separated: sanpo, iphone")
    ap.add_argument("--device", choices=DEVICES)
    ap.add_argument("--sanpo-root", type=Path)
    ap.add_argument("--sanpo-split", type=Path, help="SANPO split file, one session ID per line")
    ap.add_argument("--sanpo-max-frames", type=int)
    ap.add_argument("--iphone-root", type=Path)
    ap.add_argument(
        "--recordings", help="comma-separated recording names (default: all valid test recordings)"
    )
    ap.add_argument("--split", help="manifest split of the recordings, 'all' for every recording")
    ap.add_argument("--stride", type=int, help="take every n-th iPhone frame")
    ap.add_argument("--max-frames", type=int, help="frames per iPhone recording")
    ap.add_argument("--annotations", type=Path, action="append", help="obstacle annotation JSON (repeatable)")
    ap.add_argument("--camera-height", type=float, help="camera height above ground for the corridor [m]")
    ap.add_argument("--pitch", type=float, help="camera pitch for the corridor [deg, + = down]")
    ap.add_argument("--warn-range", type=float, help="alert range [m]")
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--recompute", action="store_true", help="ignore cached predictions")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--list-models", action="store_true", help="print models and groups and exit")
    args = ap.parse_args(argv)

    if args.list_models:
        for name in registry.names():
            i = registry.info(name)
            print(f"{name:12s} {i.kind:8s} env={i.env:9s} {i.label}")
        for group, members in registry.GROUPS.items():
            print(f"group {group}: {', '.join(members)}")
        return

    for item in args.finetuned or []:
        name, _, path = item.partition("=")
        if not path:
            ap.error(f"--finetuned expects NAME=FILE, got {item!r}")
        registry.register_checkpoint(name, Path(path))

    corridor = CorridorConfig()
    corridor_overrides = {
        k: v
        for k, v in {
            "camera_height_m": args.camera_height,
            "pitch_deg": args.pitch,
            "warn_range_m": args.warn_range,
        }.items()
        if v is not None
    }
    if corridor_overrides:
        corridor = CorridorConfig(**{**corridor.to_dict(), **corridor_overrides})
    cfg = make_config(
        args.preset,
        run_name=args.run_name,
        models=args.models,
        datasets=tuple(args.datasets.split(",")) if args.datasets else None,
        device=args.device,
        sanpo_root=args.sanpo_root,
        sanpo_split=args.sanpo_split,
        sanpo_max_frames=args.sanpo_max_frames,
        iphone_root=args.iphone_root,
        iphone_recordings=args.recordings.split(",") if args.recordings else None,
        iphone_split=args.split,
        iphone_stride=args.stride,
        iphone_max_frames=args.max_frames,
        annotations=args.annotations,
        corridor=corridor,
        warmup=args.warmup,
        recompute=args.recompute or None,
        figures=False if args.no_figures else None,
    )
    if cfg.iphone_split == "all":
        cfg.iphone_split = None
    run(cfg)


if __name__ == "__main__":
    main()
