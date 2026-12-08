"""Uploads new iPhone recordings to the Hugging Face dataset and pins the new revision (WP 1.3).

One command for adding recordings: packs every new recording (``depth.zip``), checks names, manifest and
frame alignment, uploads the new recordings and ``recordings.csv`` in one commit and writes the new commit
into ``HF_REVISION`` (``src/blindspot/data/recordings.py``); commit that line afterwards.

Recordings that are already in the dataset are never changed, so a re-run uploads only what is new. Every
recording needs a row in ``recordings.csv``, and the split of an uploaded recording cannot change. Without
``--yes`` the script only prints the plan.

Example::

    uv run --extra hub python scripts/upload_iphone.py                 # show what would be uploaded
    uv run --extra hub python scripts/upload_iphone.py --yes           # upload and pin
    uv run --extra hub python scripts/upload_iphone.py --yes --remove  # also delete the packed PNG folders
"""

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from blindspot.data import recordings, stray  # noqa: E402
from blindspot.data.datasets import MANIFEST_NAME  # noqa: E402

REVISION_FILE = Path(__file__).resolve().parent.parent / "src" / "blindspot" / "data" / "recordings.py"
_REVISION_LINE = re.compile(r'^HF_REVISION = "[0-9a-f]*"$', re.MULTILINE)
# Not uploaded: the PNG folders (packed into depth.zip) and hidden files (e.g. the download metadata).
_SKIPPED_FOLDERS = ("depth", "confidence")


def plan_upload(
    local_names: list[str],
    manifest: dict[str, recordings.ManifestEntry],
    remote_names: set[str],
    remote_manifest: Optional[dict[str, recordings.ManifestEntry]],
) -> tuple[list[str], list[str]]:
    """Decides which recordings are new and checks the manifest against the dataset.

    Args:
        local_names: Validly named recordings in the local folder.
        manifest: Local ``recordings.csv``.
        remote_names: Recordings already in the dataset.
        remote_manifest: ``recordings.csv`` of the dataset, ``None`` if it has none.

    Returns:
        (new recordings in sorted order, problems); upload only if there are no problems.
    """
    new = sorted(set(local_names) - remote_names)
    problems = [f"{n}: no row in {MANIFEST_NAME}" for n in new if n not in manifest]
    problems += [
        f"{n}: in {MANIFEST_NAME}, but neither local nor in the dataset"
        for n in sorted(set(manifest) - set(local_names) - remote_names)
    ]
    problems += [
        f"{n}: in the dataset, but missing in {MANIFEST_NAME}" for n in sorted(remote_names - set(manifest))
    ]
    for name, entry in sorted((remote_manifest or {}).items()):
        if name in manifest and manifest[name].split != entry.split:
            problems.append(
                f"{name}: split {entry.split} in the dataset cannot change to {manifest[name].split}"
            )
    return new, problems


def check_recording(rec: Path) -> Optional[str]:
    """Packs a recording if needed and checks depth frames and video alignment.

    Returns:
        A problem description, ``None`` if the recording is fine.
    """
    try:
        if (rec / "depth").is_dir():
            stray.pack_recording(rec)
        n_depth = len(stray.depth_indices(rec))
        n_video = 0
        for frame in stray.iter_video_frames(rec / "rgb.mp4"):
            if n_video == 0 and (frame.shape[1], frame.shape[0]) != stray.VIDEO_SIZE:
                return f"video is {frame.shape[1]}x{frame.shape[0]}, expected {stray.VIDEO_SIZE}"
            n_video += 1
        stray.frame_offset(n_video, n_depth)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        return str(e)
    return None


def upload_files(rec: Path) -> list[Path]:
    """Files of a recording that are uploaded (everything except the PNG folders and hidden files)."""
    files = []
    for path in sorted(rec.rglob("*")):
        parts = path.relative_to(rec).parts
        if path.is_file() and parts[0] not in _SKIPPED_FOLDERS and not any(p.startswith(".") for p in parts):
            files.append(path)
    return files


def set_revision(path: Path, revision: str) -> None:
    """Writes ``revision`` into the ``HF_REVISION = "..."`` line of ``path``.

    Raises:
        ValueError: If the file does not contain exactly one such line.
    """
    text = path.read_text()
    if len(_REVISION_LINE.findall(text)) != 1:
        raise ValueError(f'{path} must contain exactly one line HF_REVISION = "<commit>"')
    path.write_text(_REVISION_LINE.sub(f'HF_REVISION = "{revision}"', text))


def main(argv: list[str] | None = None) -> None:
    """Prints the plan and, with ``--yes``, uploads and pins the new revision.

    Args:
        argv: Command line arguments; ``None`` uses ``sys.argv``.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path, nargs="?", default=Path("data/iPhone"))
    ap.add_argument("--repo", default=recordings.HF_REPO, help="Hugging Face dataset")
    ap.add_argument("--yes", action="store_true", help="upload (otherwise only show the plan)")
    ap.add_argument(
        "--remove", action="store_true", help="delete depth/ and confidence/ of uploaded recordings"
    )
    ap.add_argument("--message", help="commit message on the Hub")
    args = ap.parse_args(argv)

    try:
        from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
        from huggingface_hub.errors import RepositoryNotFoundError
    except ImportError:
        sys.exit("huggingface_hub is missing: run with `uv run --extra hub ...` or `uv sync --extra hub`")

    manifest_path = args.root / MANIFEST_NAME
    if not manifest_path.is_file():
        sys.exit(f"{manifest_path} is missing: download the dataset first, then add rows for new recordings")
    try:
        manifest = recordings.load_manifest(manifest_path)
    except ValueError as e:
        sys.exit(f"{MANIFEST_NAME} invalid: {e}")
    valid, invalid = recordings.find_recordings(args.root)
    if invalid:
        sys.exit(f"invalid recording names (see README): {', '.join(invalid)}")

    api = HfApi()
    try:
        head = api.repo_info(args.repo, repo_type="dataset", revision="main").sha
    except RepositoryNotFoundError:
        sys.exit(f"{args.repo} not found or no access: log in with `hf auth login` (member of blindspot-fsu)")
    remote_files = api.list_repo_files(args.repo, repo_type="dataset", revision=head)
    remote_names = {f.split("/")[0] for f in remote_files if "/" in f}
    remote_manifest, remote_path = None, None
    if MANIFEST_NAME in remote_files:
        remote_path = Path(hf_hub_download(args.repo, MANIFEST_NAME, repo_type="dataset", revision=head))
        remote_manifest = recordings.load_manifest(remote_path)
    if head != recordings.HF_REVISION:
        print(f"note: the dataset is at {head[:12]}, HF_REVISION pins {recordings.HF_REVISION[:12]}")

    new, problems = plan_upload(valid, manifest, remote_names, remote_manifest)
    for name in new:
        problem = check_recording(args.root / name)
        split = manifest[name].split if name in manifest else "-"
        print(f"new: {name} (split {split})" + (f": {problem}" if problem else ""))
        if problem:
            problems.append(f"{name}: {problem}")
    manifest_changed = remote_path is None or manifest_path.read_bytes() != remote_path.read_bytes()
    if problems:
        sys.exit("not uploaded:\n  " + "\n  ".join(problems))
    if not new and not manifest_changed:
        print("nothing to upload: the dataset already has every recording and the same manifest")
        return
    ops = [
        CommitOperationAdd(str(path.relative_to(args.root)), str(path))
        for name in new
        for path in upload_files(args.root / name)
    ]
    ops.append(CommitOperationAdd(MANIFEST_NAME, str(manifest_path)))
    size = sum(Path(op.path_or_fileobj).stat().st_size for op in ops) / 1e6
    print(f"plan: {len(new)} new recordings, {MANIFEST_NAME}, {len(ops)} files, {size:.0f} MB")
    if not args.yes:
        print("dry run: add --yes to upload")
        return

    message = args.message or (f"Add {', '.join(new)}" if new else f"Update {MANIFEST_NAME}")
    info = api.create_commit(args.repo, ops, repo_type="dataset", commit_message=message, parent_commit=head)
    set_revision(REVISION_FILE, info.oid)
    print(f"uploaded {info.oid[:12]} and pinned it in HF_REVISION")
    if args.remove:
        for name in new:
            for folder in _SKIPPED_FOLDERS:
                shutil.rmtree(args.root / name / folder, ignore_errors=True)
    print("commit it: git add src/blindspot/data/recordings.py")
    print('           git commit -m "chore: pin iphone dataset with new recordings"')


if __name__ == "__main__":
    main()
