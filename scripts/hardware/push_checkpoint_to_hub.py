#!/usr/bin/env python3
"""Push a trained ICON xArm pi0.5 checkpoint to a HF *model* repo.

Uploads one checkpoint step directory -- the ``params/`` (or ``model.safetensors``)
plus its ``assets/<asset_id>/norm_stats.json``. The assets matter: serving loads
norm stats from inside the checkpoint (see serve_hardware_single.py), so a
checkpoint without them is not usable. This script refuses to upload if they are
missing. It also grabs ``hparams.json`` / ``train_metrics.jsonl`` from the parent
run directory when present, so the upload is self-documenting.

Each checkpoint lands under ``<exp>/<step>`` in the repo by default, so one model
repo can hold several steps / experiments. Pull one back with:

    uv run huggingface-cli download aayushis196/pi05-icon-arm \\
        --include 'icon_single_bird/5000/*' --local-dir ./checkpoints_dl

SAFETY: this is a shared box -- a cached HF token may belong to someone else.
Aborts unless the logged-in HF user == --expect-user, same as push_raw_to_hub.py.

Usage:
    uv run huggingface-cli login      # with YOUR write token first
    python scripts/hardware/push_checkpoint_to_hub.py --expect-user aayushis196 \\
        --checkpoint checkpoints/pi05_icon_arm_single/icon_single_bird/5000 --dry-run
    python scripts/hardware/push_checkpoint_to_hub.py --expect-user aayushis196 \\
        --checkpoint checkpoints/pi05_icon_arm_single/icon_single_bird/5000
"""

import argparse
import pathlib
import sys

from huggingface_hub import HfApi

# Files copied from the parent run dir alongside the checkpoint, if they exist.
PARENT_METADATA = ("hparams.json", "train_metrics.jsonl")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expect-user", required=True, help="abort if the logged-in HF user != this")
    p.add_argument("--checkpoint", required=True, help="checkpoint step dir, e.g. checkpoints/<cfg>/<exp>/<step>")
    p.add_argument("--repo", default="aayushis196/pi05-icon-arm", help="HF model repo to upload into")
    p.add_argument("--path-in-repo", default=None, help="destination in the repo (default: <exp>/<step>)")
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--private", dest="private", action="store_true", default=True)
    vis.add_argument("--public", dest="private", action="store_false")
    p.add_argument("--dry-run", action="store_true", help="print the plan, upload nothing")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = pathlib.Path(args.checkpoint).resolve()
    if not ckpt.is_dir():
        sys.exit(f"no such directory: {ckpt}")

    # A checkpoint step dir has params/ (jax) or model.safetensors (pytorch).
    if not (ckpt / "params").exists() and not (ckpt / "model.safetensors").exists():
        sys.exit(
            f"{ckpt} is not a checkpoint step dir (no params/ or model.safetensors). "
            f"Point --checkpoint at a <step> dir, e.g. .../icon_single_bird/5000"
        )

    # Serving needs the norm stats that live under assets/.
    assets = list(ckpt.glob("assets/*/norm_stats.json"))
    if not assets:
        sys.exit(
            f"ABORT: no assets/<asset_id>/norm_stats.json under {ckpt}. "
            f"A checkpoint without norm stats cannot be served -- upload aborted."
        )
    print(f"norm stats: {assets[0].relative_to(ckpt)}")

    # Default repo layout: <exp>/<step> (the checkpoint's last two path parts).
    path_in_repo = args.path_in_repo or f"{ckpt.parent.name}/{ckpt.name}"

    files = [p for p in ckpt.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) // 1_000_000
    parent_meta = [ckpt.parent / name for name in PARENT_METADATA if (ckpt.parent / name).is_file()]

    print(f"checkpoint : {ckpt}")
    print(f"  files    : {len(files)} ({total_mb} MB)")
    print(f"  metadata : {[m.name for m in parent_meta] or 'none found in parent'}")
    print(f"  -> {args.repo}/{path_in_repo}  (model, private={args.private})")

    api = HfApi()
    try:
        who = api.whoami()["name"]
    except Exception as e:
        sys.exit(f"ABORT: not logged in to HF ({e}). Run `huggingface-cli login` with YOUR write token.")
    print(f"Logged-in HF user: {who}")
    if who != args.expect_user:
        sys.exit(
            f"ABORT: logged-in '{who}' != --expect-user '{args.expect_user}'. "
            f"Run `huggingface-cli login` with YOUR token first."
        )

    if args.dry_run:
        print("\n--dry-run: nothing uploaded, no repo created.")
        return

    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="model",
        folder_path=str(ckpt),
        path_in_repo=path_in_repo,
        commit_message=f"add checkpoint {path_in_repo}",
    )
    for meta in parent_meta:
        api.upload_file(
            repo_id=args.repo,
            repo_type="model",
            path_or_fileobj=str(meta),
            path_in_repo=f"{path_in_repo}/{meta.name}",
            commit_message=f"add {meta.name} for {path_in_repo}",
        )
    print("DONE.")


if __name__ == "__main__":
    main()
