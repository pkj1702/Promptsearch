"""Download pi0.5 LIBERO TACO checkpoints from a HF model repo BY CHECKPOINT (run) NAME.

For ICON xArm *hardware* checkpoints use
``scripts/hardware/pull_checkpoint_from_hub.py`` instead: this script's defaults point
at the LIBERO repo and a ``/data`` cache/output path that does not exist on the robot
PC, and it does not check that a downloaded checkpoint carries the norm stats serving
needs.

Repo layout (produced by scripts/upload_to_hf.py):
    <run>/<step>/params , <run>/<step>/assets , <run>/hparams.json , <run>/*.png

A "checkpoint name" is a run name (downloads all its steps + metadata + plots), or a
specific "<run>/<step>". Files land under --out with the same layout, so a downloaded
checkpoint is immediately servable:  serve_policy ... --policy.dir <out>/<run>/<step>

Everything is written under /data (never the full root disk). train_state is not in the repo
(it was excluded at upload), so downloads are params-only (inference/eval ready).

Usage:
    uv run python scripts/download_from_hf.py --list                     # list runs in the repo
    uv run python scripts/download_from_hf.py pi05_taco_holdout8_seed7_lr1e-5_rho0_05
    uv run python scripts/download_from_hf.py pi05_bc_pretrain_32of40_seed7_lr1e-5/15000
    uv run python scripts/download_from_hf.py <name1> <name2> --out /data/aayushi/dl
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

# keep the HF cache off the (full) root disk
os.environ.setdefault("HF_HOME", "/data/aayushi/hf-cache")

# Force ONLINE for this script. Elsewhere in the hardware pipeline HF_HUB_OFFLINE=1
# is exported so the local-only LeRobot dataset (aayushis196/icon_arm) resolves
# without hitting the Hub. If that leaks into this shell, snapshot_download can't
# reach the Hub and, with nothing cached yet, dies with LocalEntryNotFoundError
# ("check your connection"). A downloader must be online, so override it here.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["HF_DATASETS_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from huggingface_hub import list_repo_files
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

DEFAULT_REPO = "aayushis196/pi05-libero-taco-checkpoints"
DEFAULT_OUT = "/data/aayushi/checkpoints/pi05_libero_taco"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="checkpoint/run name(s), e.g. pi05_taco_... or <run>/<step>")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"HF model repo. Default {DEFAULT_REPO}.")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"local dir to download into. Default {DEFAULT_OUT}.")
    ap.add_argument("--list", action="store_true", help="list available run names (with step dirs) and exit")
    ap.add_argument(
        "--params-only",
        action="store_true",
        help="fetch only <run>/<step>/params (skip assets/pngs/hparams) — smallest download",
    )
    args = ap.parse_args()

    try:
        files = list_repo_files(args.repo, repo_type="model")
    except Exception as e:
        sys.exit(f"could not list repo '{args.repo}': {e}")

    if args.list:
        runs: dict[str, set[str]] = {}
        for f in files:
            parts = f.split("/")
            run = parts[0]
            step = parts[1] if len(parts) > 1 and parts[1].isdigit() else ""
            runs.setdefault(run, set())
            if step:
                runs[run].add(step)
        print(f"{len(runs)} runs in {args.repo}:")
        for r in sorted(runs):
            steps = ",".join(sorted(runs[r], key=int)) if runs[r] else "(no step dirs)"
            print(f"  {r}   steps=[{steps}]")
        return

    if not args.names:
        sys.exit("provide checkpoint name(s), or --list to see what's available")

    # build allow-patterns; fnmatch '*' spans '/', and the trailing '/' anchors the exact name
    # so a prefix like 'pi05_taco_qkv_task3' won't also grab 'pi05_taco_qkv_task3_seed7...'.
    patterns: list[str] = []
    for raw_name in args.names:
        n = raw_name.strip("/")
        if args.params_only:
            patterns += [f"{n}/params/*", f"{n}/*/params/*"]
        else:
            patterns += [f"{n}/*"]
    # sanity: warn about names not present in the repo
    present = {f.split("/")[0] for f in files}
    for n in args.names:
        top = n.strip("/").split("/")[0]
        if top not in present:
            print(f"[warn] '{top}' not found in {args.repo} (use --list)")

    print(f"Downloading {args.names} from {args.repo} -> {args.out}  (HF_HOME={os.environ['HF_HOME']})")
    attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            snapshot_download(
                repo_id=args.repo,
                repo_type="model",
                allow_patterns=patterns,
                local_dir=args.out,
                max_workers=4,
            )
            break
        except LocalEntryNotFoundError as e:
            if attempt < attempts:
                print(f"[retry {attempt}/{attempts - 1}] Hub HEAD/download failed, retrying: {e}")
                continue
            sys.exit(
                "\nDownload failed: could not reach the Hub and the files are not cached.\n"
                "  - This script forces HF_HUB_OFFLINE=0, so a leaked offline flag is not the cause here.\n"
                f"  - Check the network on this machine and that HF_HOME ({os.environ['HF_HOME']}) is writable.\n"
                f"  - Confirm the repo/name exists and is accessible: `huggingface-cli repo info {args.repo}` "
                "(a private repo needs `huggingface-cli login`).\n"
                f"  ({e})"
            )
    print("\nDone. Downloaded checkpoints:")
    for n in args.names:
        p = pathlib.Path(args.out) / n.strip("/")
        print(f"  {p}" + ("" if p.exists() else "   (nothing matched — check the name)"))


if __name__ == "__main__":
    main()
