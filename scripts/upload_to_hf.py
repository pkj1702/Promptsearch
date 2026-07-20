"""Upload final-step checkpoints (params+assets) to a HF *model* repo and libero_eval to a
HF *dataset* repo.

SAFETY: aborts unless the logged-in HF user == --expect-user, so it cannot push to a
colleague's cached-token account (this shared box's cached token is someone else's).
train_state is always excluded (resume-only, ~60% of size).

Usage:
    hf auth login            # with YOUR write token first
    uv run python scripts/upload_to_hf.py \
        --expect-user aayushis196\
        --model-repo  aayushis196/pi05-libero-taco-checkpoints \
        --dataset-repo aayushis196/pi05-libero-taco-eval \
        --dry-run                       # inspect the plan, then drop --dry-run
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from huggingface_hub import CommitOperationAdd, HfApi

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
    # create_repo(exist_ok=True) does NOT change an existing repo's visibility — enforce it here
    # so re-running with --public flips a repo that was first made private.
    for rid, rtype in [(args.model_repo, "model"), (args.dataset_repo, "dataset")]:
        try:
            api.update_repo_settings(repo_id=rid, repo_type=rtype, private=args.private)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] could not set visibility on {rid} (private={args.private}): {e}")
    print(f"repos set to {'PRIVATE' if args.private else 'PUBLIC'}.")

    # Files already in the repo — skip re-uploading these (only NEW files get uploaded).
    try:
        existing = set(api.list_repo_files(args.model_repo, repo_type="model"))
    except Exception:  # noqa: BLE001
        existing = set()

    extra_ops = []  # metadata files batched into ONE commit (HF caps commits at 128/hour)
    for name, base in plan:
        rel = base.relative_to(CKPT_BASE)  # <run>/<step>
        if any(f.startswith(f"{rel}/params/") for f in existing):
            print(f"\n>>> {rel}: params already in repo — skipping folder")
        elif not (base / "params").is_dir():
            # run was deleted/moved after the plan was built (shared box, active cleanup)
            print(f"\n>>> {rel}: gone since plan was built — skipping")
            continue
        else:
            print(f"\n>>> uploading {rel} ...")
            api.upload_folder(
                repo_id=args.model_repo, repo_type="model",
                folder_path=str(base), path_in_repo=str(rel),
                ignore_patterns=["train_state", "train_state/*"],
                commit_message=f"add {rel}",
            )
        # run-level metadata (hparams + per-step metrics + TACO plot PNGs): upload only if MISSING.
        extras = [CKPT_BASE / name / f for f in ("hparams.json", "train_metrics.jsonl")]
        extras += sorted((CKPT_BASE / name).glob("*.png"))  # loss curves, drift, dual/penalty diagnostics
        for fp in extras:
            if fp.exists() and f"{name}/{fp.name}" not in existing:
                print(f"    + {name}/{fp.name} (queued)")
                extra_ops.append(CommitOperationAdd(path_in_repo=f"{name}/{fp.name}",
                                                    path_or_fileobj=str(fp)))
    if extra_ops:
        print(f"\n>>> committing {len(extra_ops)} metadata files in one commit ...")
        api.create_commit(repo_id=args.model_repo, repo_type="model", operations=extra_ops,
                          commit_message="add run metadata (hparams, metrics, plots)")

    # libero_eval (dataset repo): skip entirely if nothing is new; else one upload_folder
    # (which server-dedups the already-present files, so nothing is re-transferred).
    try:
        eval_existing = set(api.list_repo_files(args.dataset_repo, repo_type="dataset"))
    except Exception:  # noqa: BLE001
        eval_existing = set()
    eval_rel = {str(p.relative_to(EVAL_DIR)) for p in EVAL_DIR.rglob("*") if p.is_file()}
    new_eval = eval_rel - eval_existing
    if new_eval:
        print(f"\n>>> libero_eval: {len(new_eval)} new files -> {args.dataset_repo}")
        api.upload_folder(repo_id=args.dataset_repo, repo_type="dataset",
                          folder_path=str(EVAL_DIR), path_in_repo=".",
                          commit_message="add/update libero_eval results + videos")
    else:
        print(f"\n>>> libero_eval: all {len(eval_rel)} files already in repo — skipping")
    print("\nDONE.")


if __name__ == "__main__":
    main()
