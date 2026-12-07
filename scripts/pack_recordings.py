"""Packs the depth and confidence PNGs of iPhone recordings into one ``depth.zip`` each (WP 1.3).

A Stray Scanner export has two PNGs per frame (about 750 files per minute); packed, a recording has about
six files, which makes the Hugging Face dataset much faster to download and upload. Packing is lossless and
checked against the PNGs. Run it on every new recording before uploading it.

Example::

    uv run python scripts/pack_recordings.py data/iPhone            # pack, keep the PNG folders
    uv run python scripts/pack_recordings.py data/iPhone --remove   # pack and delete depth/ and confidence/
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from blindspot.data import recordings, stray  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    """Packs every validly named recording that still has PNG folders.

    Args:
        argv: Command line arguments; ``None`` uses ``sys.argv``.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path, nargs="?", default=Path("data/iPhone"))
    ap.add_argument("--remove", action="store_true", help="delete depth/ and confidence/ after packing")
    ap.add_argument("--force", action="store_true", help="pack again even if depth.zip exists")
    args = ap.parse_args(argv)

    valid, invalid = recordings.find_recordings(args.root)
    if invalid:
        print(f"skipped (invalid names): {', '.join(invalid)}")
    ok = True
    for name in valid:
        rec = args.root / name
        packed = rec / recordings.PACKED_DEPTH
        if not (rec / "depth").is_dir():
            print(f"{name}: already packed")
            continue
        if packed.is_file() and not (args.force or args.remove):  # --remove only after a checked pack
            print(f"{name}: depth.zip exists (--force packs again)")
        else:
            try:
                stray.pack_recording(rec)
            except ValueError as e:
                print(f"{name}: FAILED: {e}")
                ok = False
                continue
            n = len(stray.DepthFrames(rec).indices)
            print(f"{name}: {n} frames -> {packed.stat().st_size / 1e6:.1f} MB")
        if args.remove:
            shutil.rmtree(rec / "depth")
            shutil.rmtree(rec / "confidence", ignore_errors=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
