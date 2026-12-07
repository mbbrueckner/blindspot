"""Downloads our iPhone recordings (WP 1.3) from the private Hugging Face dataset into ``data/iPhone``.

Needs read access to the ``blindspot-fsu`` organization: log in once with ``hf auth login``. By default the
revision pinned in ``blindspot.data.recordings.HF_REVISION`` is downloaded, so every evaluation sees the same
data; ``--revision main`` gets the newest state. Files that are already up to date are skipped.

Example::

    uv run --extra hub python scripts/download_iphone.py                  # everything
    uv run --extra hub python scripts/download_iphone.py --split test     # only the test recordings
    uv run --extra hub python scripts/download_iphone.py --recordings in_corridor_day_wall_01
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from blindspot.data import recordings  # noqa: E402
from blindspot.data.datasets import MANIFEST_NAME  # noqa: E402

# Files in the repository root that are always downloaded (dataset card and manifest).
ROOT_FILES = ("README.md", MANIFEST_NAME)


def select_patterns(
    manifest: Optional[dict[str, recordings.ManifestEntry]],
    split: Optional[str] = None,
    names: Optional[list[str]] = None,
) -> Optional[list[str]]:
    """Builds the ``allow_patterns`` for the download.

    Args:
        manifest: Parsed manifest of the revision, ``None`` if the repository has none.
        split: Only recordings with this split in the manifest.
        names: Only these recordings.

    Returns:
        Glob patterns of the root files and the selected recording folders, or ``None`` for everything.

    Raises:
        ValueError: If a split is requested without a manifest, a name is invalid or not in the manifest,
            or the selection is empty.
    """
    if split is None and names is None:
        return None
    if split is not None and manifest is None:
        raise ValueError(f"--split needs {MANIFEST_NAME} in the dataset, but this revision has none")
    selected = list(names) if names is not None else list(manifest)
    for name in selected:
        recordings.parse_recording_name(name)
        if manifest is not None and name not in manifest:
            raise ValueError(f"Recording {name!r} is not in {MANIFEST_NAME}")
    if split is not None:
        selected = [n for n in selected if manifest[n].split == split]
    if not selected:
        raise ValueError("The selection contains no recording")
    return list(ROOT_FILES) + [f"{name}/*" for name in sorted(selected)]


def _read_manifest(repo: str, revision: str) -> Optional[dict[str, recordings.ManifestEntry]]:
    """Downloads and parses the manifest of a revision, ``None`` if the repository has none."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        path = hf_hub_download(repo, MANIFEST_NAME, repo_type="dataset", revision=revision)
    except EntryNotFoundError:
        return None
    return recordings.load_manifest(Path(path))


def main(argv: list[str] | None = None) -> None:
    """Downloads the selected recordings and lists what is now in the target folder.

    Args:
        argv: Command line arguments; ``None`` uses ``sys.argv``.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("data/iPhone"), help="target folder")
    ap.add_argument("--repo", default=recordings.HF_REPO, help="Hugging Face dataset")
    ap.add_argument(
        "--revision", default=recordings.HF_REVISION, help="commit, branch or tag (default: pinned)"
    )
    ap.add_argument(
        "--split", choices=recordings.SPLITS, help="only recordings of this split (needs manifest)"
    )
    ap.add_argument("--recordings", help="comma-separated recording names")
    args = ap.parse_args(argv)

    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
    except ImportError:
        sys.exit("huggingface_hub is missing: run with `uv run --extra hub ...` or `uv sync --extra hub`")

    names = [n.strip() for n in args.recordings.split(",") if n.strip()] if args.recordings else None
    try:
        manifest = _read_manifest(args.repo, args.revision) if args.split or names else None
        patterns = select_patterns(manifest, args.split, names)
        snapshot_download(
            args.repo,
            repo_type="dataset",
            revision=args.revision,
            local_dir=args.out,
            allow_patterns=patterns,
        )
    except RepositoryNotFoundError:
        sys.exit(f"{args.repo} not found or no access: log in with `hf auth login` (member of blindspot-fsu)")
    except RevisionNotFoundError:
        sys.exit(f"Revision {args.revision!r} does not exist in {args.repo}")
    except ValueError as e:
        sys.exit(str(e))

    valid, invalid = recordings.find_recordings(args.out)
    print(f"{args.repo}@{args.revision[:12]} -> {args.out}: {len(valid)} recordings")
    if invalid:
        print(f"invalid names (skipped by the loader): {', '.join(invalid)}")
    if not (args.out / MANIFEST_NAME).is_file():
        print(f"no {MANIFEST_NAME}: the evaluation treats every recording as test data")
    print(f"check them with: uv run python scripts/check_recordings.py {args.out}")


if __name__ == "__main__":
    main()
