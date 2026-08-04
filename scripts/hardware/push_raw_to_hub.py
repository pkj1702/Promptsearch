#!/usr/bin/env python3
"""Push raw rollout recordings to a HF *dataset* repo, in place of rsyncing them
to the GPU box directly.

Uploads the ``rollout_*/{rollout.npz,meta.json}`` tree under ``--raw-root`` (the
pre-conversion raw data, not a LeRobot dataset -- kept in its own repo, separate
from ``aayushis196/icon_arm``, the converted dataset ``push_dataset_to_hub.py``
publishes). On the GPU box, pull it back down with:

    uv run huggingface-cli download aayushis196/icon_arm-raw --repo-type dataset --local-dir ~/icon_arm_data/raw

Safe to re-run after every collection session: already-uploaded files are
skipped (checked against the repo's current file list), so only new rollouts
transfer.

SAFETY: this is a shared box -- a cached HF token here may belong to someone
else. Aborts unless the logged-in HF user == --expect-user, same convention as
scripts/upload_to_hf.py / scripts/hardware/push_dataset_to_hub.py.

Usage:
    uv run huggingface-cli login      # with YOUR write token first
    python scripts/hardware/push_raw_to_hub.py --expect-user aayushis196 --dry-run
    python scripts/hardware/push_raw_to_hub.py --expect-user aayushis196
"""

import argparse
import os
import pathlib
import sys

from huggingface_hub import HfApi


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expect-user", required=True, help="abort if the logged-in HF user != this")
    p.add_argument(
        "--raw-root",
        default=os.environ.get("ICON_RAW_ROOT", os.path.expanduser("~/icon_arm_data/raw")),
        help="root of the recorder output: <raw-root>/<split>/<task>/rollout_*/",
    )
    p.add_argument("--repo", default="aayushis196/icon_arm-raw", help="HF dataset repo for the raw recordings")
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--private", dest="private", action="store_true", default=True)
    vis.add_argument("--public", dest="private", action="store_false")
    p.add_argument("--dry-run", action="store_true", help="print the plan, upload nothing")
    return p.parse_args()


def main():
    args = parse_args()
    root = pathlib.Path(args.raw_root)
    if not root.is_dir():
        sys.exit(f"no such directory: {root}")

    api = HfApi()
    try:
        who = api.whoami()["name"]
    except Exception as e:  # noqa: BLE001
        sys.exit(f"ABORT: not logged in to HF ({e}). Run `huggingface-cli login` with YOUR write token.")
    print(f"Logged-in HF user: {who}")
    if who != args.expect_user:
        sys.exit(
            f"ABORT: logged-in '{who}' != --expect-user '{args.expect_user}'. "
            f"Run `huggingface-cli login` with YOUR token first."
        )

    local_files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if not local_files:
        sys.exit(f"no files under {root}")

    # read-only: works whether or not the repo exists yet, so the dry-run path
    # below never has to create/touch anything on the Hub.
    try:
        existing = set(api.list_repo_files(args.repo, repo_type="dataset"))
    except Exception:  # noqa: BLE001
        existing = set()
    new_files = local_files - existing

    total_mb = sum((root / f).stat().st_size for f in local_files) // 1_000_000
    print(
        f"{root}: {len(local_files)} files ({total_mb} MB), {len(new_files)} new -> "
        f"{args.repo}  (private={args.private})"
    )
    if not new_files:
        print("nothing new -- skipping upload")
        return
    if args.dry_run:
        print("\n--dry-run: nothing uploaded, no repo created.")
        return

    api.create_repo(args.repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=str(root),
        path_in_repo=".",
        commit_message=f"add {len(new_files)} file(s)",
    )
    print("DONE.")


if __name__ == "__main__":
    main()
