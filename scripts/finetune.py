r"""Fine-tunes ZipDepth to metric depth on SANPO frames (and optionally our iPhone recordings), WP 2.3.

Example::

    uv run python scripts/finetune.py --out results/ft/zip_01.pt \
        --extra-train-root data/sanpo/synthetic --extra-val-root data/sanpo/synthetic_val
    uv run python scripts/run_eval.py --finetuned zip_01=results/ft/zip_01.pt --models zipdepth,zip_01

The validation sessions must not be used for training. Our iPhone test recordings are never used here:
only recordings with ``split = train`` in the manifest are loaded; the end of each one is used for
validation (``--iphone-val-fraction``).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from blindspot.data import sanpo  # noqa: E402
from blindspot.data.datasets import load_iphone, load_sanpo  # noqa: E402
from blindspot.train.finetune import fine_tune  # noqa: E402


def _all_sessions(root: Path) -> list[str]:
    """Lists the downloaded session folders (those with a ``description.json``) below ``root``."""
    return sorted(p.name for p in root.iterdir() if (p / "description.json").is_file())


def split_recordings(samples: list, val_fraction: float) -> tuple[list, list]:
    """Splits every recording in time: the first part trains, the last ``val_fraction`` validates.

    Args:
        samples: Frames in recording order with the tag ``recording``.
        val_fraction: Share of each recording at its end, in [0, 1).

    Returns:
        (train frames, validation frames).
    """
    by_recording: dict[str, list] = {}
    for s in samples:
        by_recording.setdefault(s.tags["recording"], []).append(s)
    train, val = [], []
    for frames in by_recording.values():
        cut = len(frames) - int(round(len(frames) * val_fraction))
        train += frames[:cut]
        val += frames[cut:]
    return train, val


def main() -> None:
    """Parses the arguments, loads the frames and runs the fine-tuning."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="checkpoint file to write, e.g. results/ft/a.pt")
    ap.add_argument("--sanpo-root", type=Path, default=Path("data/sanpo/real"))
    ap.add_argument("--train-split", type=Path, default=Path("planning/splits/sanpo_real_train.txt"))
    ap.add_argument("--val-split", type=Path, default=Path("planning/splits/sanpo_real_val.txt"))
    ap.add_argument(
        "--extra-train-root",
        type=Path,
        action="append",
        default=[],
        help="folder of downloaded SANPO sessions, all used for training (e.g. data/sanpo/synthetic)",
    )
    ap.add_argument(
        "--extra-val-root",
        type=Path,
        action="append",
        default=[],
        help="folder of downloaded SANPO sessions, all used for validation (e.g. data/sanpo/synthetic_val)",
    )
    ap.add_argument(
        "--iphone-root", type=Path, help="our recordings; only the manifest split 'train' is used"
    )
    ap.add_argument("--iphone-stride", type=int, default=10)
    ap.add_argument(
        "--iphone-val-fraction",
        type=float,
        default=0.2,
        help="last part of every training recording that is used for validation instead",
    )
    ap.add_argument("--iphone-share", type=float, help="share of our recordings in each batch")
    ap.add_argument("--cosine", action="store_true", help="cosine learning rate decay")
    ap.add_argument("--warmup", type=int, default=0, help="steps of linear learning rate warm-up")
    ap.add_argument(
        "--grad-synthetic-only",
        action="store_true",
        help="gradient loss only on frames from a folder with 'synthetic' in its name",
    )
    ap.add_argument("--near-weight", type=float, default=1.0, help="loss weight of pixels below 2 m")
    ap.add_argument("--grad-weight", type=float, default=0.0, help="weight of the gradient loss")
    ap.add_argument(
        "--upstream",
        action="store_true",
        help="train with the original ZipDepth trainer and recipe "
        "(needs `uv run --with albumentations --with PyTurboJPEG`); "
        "uses --steps, --batch-size, --lr (peak) and --seed",
    )
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5, help="encoder learning rate (decoder: 10x)")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train = load_sanpo(args.sanpo_root, sanpo.read_session_ids(args.train_split))
    for root in args.extra_train_root:
        extra = load_sanpo(root, sessions=_all_sessions(root))
        for s in extra:
            s.tags["synthetic"] = "synthetic" in root.name
        train += extra
    own_val = []
    if args.iphone_root:
        recordings, skipped = load_iphone(args.iphone_root, split="train", stride=args.iphone_stride)
        own_train, own_val = split_recordings(recordings, args.iphone_val_fraction)
        train += own_train
        if skipped:
            print(f"Skipped recordings: {skipped}")
    val = load_sanpo(args.sanpo_root, sanpo.read_session_ids(args.val_split))
    for root in args.extra_val_root:
        val += load_sanpo(root, sessions=_all_sessions(root))
    val += own_val
    if args.upstream:
        from blindspot.train.upstream import fine_tune_upstream

        fine_tune_upstream(
            train, val, args.out, steps=args.steps, batch_size=args.batch_size, lr=args.lr, seed=args.seed
        )
        print(f"Saved the final checkpoint to {args.out}")
        return
    fine_tune(
        train,
        val,
        args.out,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        freeze_encoder=args.freeze_encoder,
        eval_every=args.eval_every,
        device=args.device,
        seed=args.seed,
        cosine=args.cosine,
        iphone_share=args.iphone_share,
        near_weight=args.near_weight,
        grad_weight=args.grad_weight,
        warmup=args.warmup,
        grad_synthetic_only=args.grad_synthetic_only,
    )
    print(f"Saved the best checkpoint to {args.out}")


if __name__ == "__main__":
    main()
