#!/usr/bin/env python3
"""Push recorded POLICY rollouts to a HF *dataset* repo.

The eval counterpart of ``push_raw_to_hub.py`` (which uploads teleop demos). These are
what ``deploy_node.py --save-dir`` writes: ``<group>/<task>/rollout_NNN/`` holding a
``rollout.npz`` plus ``meta.json``. They land in their own repo, separate from both the
demos (``icon_arm-raw``) and the converted training set (``icon_arm``), because they are
evaluation evidence rather than training data.

Every rollout is opened before upload and skipped if it does not load. A rollout
interrupted mid-compression leaves a truncated npz -- and the dangerous case is the one
that still *loads* but silently lost the cameras written last, so the frame count and
camera list are reported for anything that looks short.

Rollouts are large (a 500-step 3-camera run is ~1.4 GB), so upload selectively rather
than pushing the whole tree by habit. Name groups or tasks to narrow it.

SAFETY: this is a shared box -- a cached HF token may belong to someone else. Aborts
unless the logged-in HF user == --expect-user, same as the other push_* scripts.

Usage:
    huggingface-cli login                       # once, with YOUR write token
    python scripts/hardware/push_rollouts_to_hub.py --expect-user aayushis196 --dry-run
    python scripts/hardware/push_rollouts_to_hub.py --expect-user aayushis196 sft_blocks
    python scripts/hardware/push_rollouts_to_hub.py --expect-user aayushis196 \\
        sft_blocks/stack_the_blocks
"""

import argparse
import json
import os
import pathlib
import sys

import numpy as np
from huggingface_hub import HfApi

DEFAULT_ROOT = "~/icon_arm_data/policy_rollouts"
DEFAULT_REPO = "aayushis196/icon_arm-rollouts"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("filters", nargs="*", help="only push rollouts whose path contains one of these (e.g. sft_blocks)")
    p.add_argument("--expect-user", required=True, help="abort if the logged-in HF user != this")
    p.add_argument("--rollout-root", default=os.environ.get("ICON_ROLLOUT_ROOT", DEFAULT_ROOT))
    p.add_argument("--repo", default=DEFAULT_REPO, help=f"HF dataset repo. Default {DEFAULT_REPO}.")
    # Public by default, unlike the other push_* scripts. Rollouts are large (a 500-step
    # 3-camera run is ~1.4 GB) and a private repo of them exhausts the free private-storage
    # quota almost immediately, whereas public repos have no practical limit. Every sibling
    # repo in this project (icon_arm-raw, pi05-icon-arm, the LIBERO checkpoints) is public
    # for the same reason. Pass --private only for a repo you intend to keep small.
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--public", dest="private", action="store_false", default=False)
    vis.add_argument("--private", dest="private", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the plan, upload nothing")
    return p.parse_args()


def inspect(rollout_dir: pathlib.Path) -> dict:
    """Open the npz and summarise it. ``ok`` is False for a truncated/unreadable file."""
    npz = rollout_dir / "rollout.npz"
    info = {"ok": False, "frames": 0, "cameras": [], "mb": 0, "why": ""}
    if not npz.is_file():
        info["why"] = "no rollout.npz"
        return info
    info["mb"] = npz.stat().st_size // 1_000_000
    try:
        z = np.load(npz)
        info["frames"] = int(z["state"].shape[0]) if "state" in z else 0
        info["cameras"] = sorted(k for k in z.files if k.startswith("camera_"))
        info["ok"] = True
    except Exception as e:  # truncated zip, unreadable member, ...
        info["why"] = type(e).__name__
        return info

    # A rollout that loads can still be missing cameras the writer never reached.
    meta = rollout_dir / "meta.json"
    if meta.is_file():
        try:
            m = json.loads(meta.read_text())
            expected = m.get("cameras") or []
            missing = [c for c in expected if c not in info["cameras"]]
            if missing:
                info["why"] = f"TRUNCATED: meta lists {expected}, npz has {info['cameras']}"
                info["ok"] = False
            elif m.get("num_frames") and info["frames"] != m["num_frames"]:
                info["why"] = f"frame count {info['frames']} != meta {m['num_frames']}"
        except Exception:  # noqa: BLE001 -- meta is advisory
            pass
    return info


def main():
    args = parse_args()
    root = pathlib.Path(os.path.expanduser(args.rollout_root))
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

    rollouts = sorted(p.parent for p in root.rglob("rollout.npz"))
    if args.filters:
        rollouts = [r for r in rollouts if any(f in str(r.relative_to(root)) for f in args.filters)]
    if not rollouts:
        sys.exit(f"no rollouts under {root}" + (f" matching {args.filters}" if args.filters else ""))

    try:
        existing = set(api.list_repo_files(args.repo, repo_type="dataset"))
    except Exception:  # noqa: BLE001 -- repo may not exist yet
        existing = set()

    good, bad, skipped, total_mb = [], [], [], 0
    for r in rollouts:
        rel = r.relative_to(root).as_posix()
        info = inspect(r)
        if not info["ok"]:
            bad.append((rel, info))
            continue
        if f"{rel}/rollout.npz" in existing:
            skipped.append(rel)
            continue
        good.append((rel, info))
        total_mb += info["mb"]

    print(f"\n{root}  ->  {args.repo}  (dataset, private={args.private})")
    for rel, info in good:
        print(f"  UPLOAD  {rel:52s} {info['frames']:5d} frames  {len(info['cameras'])} cam  {info['mb']:5d} MB")
    for rel in skipped:
        print(f"  skip    {rel:52s} already in repo")
    for rel, info in bad:
        print(f"  BAD     {rel:52s} {info['why']}")

    print(f"\n{len(good)} to upload ({total_mb} MB), {len(skipped)} already there, {len(bad)} unusable")
    if bad:
        print("Unusable rollouts are NOT uploaded -- a truncated npz is worse than a missing one.")
    if not good:
        print("nothing to do")
        return
    if args.dry_run:
        print("\n--dry-run: nothing uploaded, no repo created.")
        return

    api.create_repo(args.repo, repo_type="dataset", private=args.private, exist_ok=True)
    # create_repo(exist_ok=True) does NOT change an existing repo's visibility, so a repo
    # first created private stays private however this is invoked afterwards -- and a
    # private repo of 500-frame rollouts hits the free private-storage quota fast
    # ("Private repository storage limit reached"). Enforce it explicitly, as
    # push_checkpoint_to_hub.py does.
    try:
        api.update_repo_settings(repo_id=args.repo, repo_type="dataset", private=args.private)
        print(f"repo set to {'PRIVATE' if args.private else 'PUBLIC'}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] could not set visibility on {args.repo} (private={args.private}): {e}")
    for rel, info in good:
        print(f"\n>>> {rel} ({info['mb']} MB) ...")
        api.upload_folder(
            repo_id=args.repo,
            repo_type="dataset",
            folder_path=str(root / rel),
            path_in_repo=rel,
            commit_message=f"add policy rollout {rel}",
        )
    print("\nDONE.")


if __name__ == "__main__":
    main()
