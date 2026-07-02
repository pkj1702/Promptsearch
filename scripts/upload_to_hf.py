"""Upload final-step checkpoints (params+assets) to a HF *model* repo and libero_eval to a
HF *dataset* repo.

SAFETY: aborts unless the logged-in HF user == --expect-user, so it cannot push to a
colleague's cached-token account (this shared box's cached token is someone else's).
train_state is always excluded (resume-only, ~60% of size).

Usage:
    hf auth login            # with YOUR write token first
    uv run python scripts/upload_to_hf.py \
        --expect-user <your_hf_username> \
        --model-repo  <your_hf_username>/pi05-libero-taco-checkpoints \
        --dataset-repo <your_hf_username>/pi05-libero-taco-eval \
        --dry-run                       # inspect the plan, then drop --dry-run
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from huggingface_hub import HfApi

CKPT_BASE = pathlib.Path("/data/aayushi/checkpoints/pi05_libero_taco")
EVAL_DIR = pathlib.Path("/data/aayushi/libero_eval")


def final_step_dir(run: pathlib.Path) -> pathlib.Path | None:
    """Highest numeric step dir under `run` (or `run` itself if params/ sits at root)."""
    steps = sorted(int(p.name) for p in run.iterdir() if p.is_dir() and p.name.isdigit())
    base = run / str(steps[-1]) if steps else run
    return base if (base / "params").is_dir() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expect-user", required=True, help="abort if the logged-in HF user != this")
    ap.add_argument("--model-repo", required=True, help="e.g. you/pi05-libero-taco-checkpoints")
    ap.add_argument("--dataset-repo", required=True, help="e.g. you/pi05-libero-taco-eval")
    vis = ap.add_mutually_exclusive_group()
    vis.add_argument("--private", dest="private", action="store_true", default=True)
    vis.add_argument("--public", dest="private", action="store_false")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, upload nothing")
    args = ap.parse_args()

    api = HfApi()
    try:
        who = api.whoami()["name"]
    except Exception as e:  # noqa: BLE001
        sys.exit(f"ABORT: not logged in to HF ({e}). Run `hf auth login` with YOUR write token.")
    print(f"Logged-in HF user: {who}")
    if who != args.expect_user:
        sys.exit(f"ABORT: logged-in '{who}' != --expect-user '{args.expect_user}'. "
                 f"Run `hf auth login` with YOUR token first.")

    plan = []
    for run in sorted(p for p in CKPT_BASE.iterdir() if p.is_dir()):
        base = final_step_dir(run)
        if base is None:
            print(f"  skip {run.name} (no params/)")
            continue
        plan.append((run.name, base))

    print(f"\nPlan: {len(plan)} runs (final-step params+assets, NO train_state) -> "
          f"{args.model_repo}  (private={args.private})")
    for name, base in plan:
        print(f"   {base.relative_to(CKPT_BASE)}")
    print(f"libero_eval ({sum(f.stat().st_size for f in EVAL_DIR.rglob('*') if f.is_file())//1_000_000} MB) "
          f"-> {args.dataset_repo}")
    if args.dry_run:
        print("\n--dry-run: nothing uploaded.")
        return

    api.create_repo(args.model_repo, repo_type="model", private=args.private, exist_ok=True)
    api.create_repo(args.dataset_repo, repo_type="dataset", private=args.private, exist_ok=True)

    for name, base in plan:
        rel = base.relative_to(CKPT_BASE)  # <run>/<step>
        print(f"\n>>> uploading {rel} ...")
        api.upload_folder(
            repo_id=args.model_repo, repo_type="model",
            folder_path=str(base), path_in_repo=str(rel),
            ignore_patterns=["train_state", "train_state/*"],
            commit_message=f"add {rel}",
        )
        # run-level metadata (self-documenting): hparams + per-step metrics if present.
        for extra in ("hparams.json", "train_metrics.jsonl"):
            fp = CKPT_BASE / name / extra
            if fp.exists():
                api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"{name}/{extra}",
                                repo_id=args.model_repo, repo_type="model",
                                commit_message=f"add {name}/{extra}")
    print(f"\n>>> uploading libero_eval ...")
    api.upload_folder(repo_id=args.dataset_repo, repo_type="dataset",
                      folder_path=str(EVAL_DIR), path_in_repo=".",
                      commit_message="add libero_eval results + videos")
    print("\nDONE.")


if __name__ == "__main__":
    main()
