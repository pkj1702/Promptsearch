#!/usr/bin/env python3
"""Pull an ICON xArm pi0.5 checkpoint from the HF model repo, ready to serve.

The counterpart to ``push_checkpoint_to_hub.py``, which uploads each checkpoint to
``<exp>/<step>``. Name what you want in those terms:

    icon_pretrain_3task/14999    one step
    icon_pretrain_3task          every step of that run

Unlike ``scripts/download_from_hf.py`` (LIBERO defaults, and a ``/data`` cache path
that does not exist on the robot PC) this defaults to the hardware repo and writes
under ``./checkpoints``, so it needs no environment overrides here.

After downloading it verifies the checkpoint is actually *servable* -- ``params/``
plus ``assets/<asset_id>/norm_stats.json``. Serving loads norm stats from inside the
checkpoint, so one without them is dead weight, and finding that out at the robot with
the arm powered is the wrong time. ``train_state/`` is resume-only and never uploaded,
so downloads are inference-ready by construction.

Usage:
    python scripts/hardware/pull_checkpoint_from_hub.py --list
    python scripts/hardware/pull_checkpoint_from_hub.py icon_pretrain_3task/14999
    python scripts/hardware/pull_checkpoint_from_hub.py icon_pretrain_3task/14999 --out ./checkpoints
"""

import argparse
import pathlib
import sys

from huggingface_hub import list_repo_files, snapshot_download

DEFAULT_REPO = "aayushis196/pi05-icon-arm"
DEFAULT_OUT = "checkpoints"
# Keep in sync with serve_hardware_single.py's --asset-id default, so the serve command
# printed after a download only spells the flag out when it is actually needed.
SERVE_DEFAULT_ASSET_ID = "aayushis196/icon_arm"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="<exp>/<step> or <exp> (all its steps)")
    p.add_argument("--repo", default=DEFAULT_REPO, help=f"HF model repo. Default {DEFAULT_REPO}.")
    p.add_argument("--out", default=DEFAULT_OUT, help=f"local dir to download into. Default ./{DEFAULT_OUT}.")
    p.add_argument("--list", action="store_true", help="list the runs/steps in the repo and exit")
    return p.parse_args()


def index(files: list[str]) -> dict[str, set[str]]:
    """Repo file list -> {exp: {step, ...}}, from the <exp>/<step>/... layout."""
    runs: dict[str, set[str]] = {}
    for f in files:
        parts = f.split("/")
        if len(parts) >= 2:
            runs.setdefault(parts[0], set()).add(parts[1])
    return runs


def normalize(name: str, repo: str) -> str:
    """Strip a pasted ``<owner>/<repo>/`` prefix so the full Hub path also works."""
    name = name.strip("/")
    if name.startswith(repo + "/"):
        return name[len(repo) + 1 :]
    return name


def main():
    args = parse_args()

    try:
        files = list_repo_files(args.repo, repo_type="model")
    except Exception as e:
        sys.exit(f"could not list repo '{args.repo}': {e}\nIf it is private, run `huggingface-cli login` first.")

    runs = index(files)

    if args.list:
        print(f"{len(runs)} run(s) in {args.repo}:")
        for exp in sorted(runs):
            steps = ",".join(sorted(runs[exp], key=lambda s: int(s) if s.isdigit() else -1))
            print(f"  {exp}   steps=[{steps}]")
        return

    if not args.names:
        sys.exit("name a checkpoint (e.g. icon_pretrain_3task/14999), or --list to see what is available")

    names = [normalize(n, args.repo) for n in args.names]

    patterns: list[str] = []
    for n in names:
        exp = n.split("/")[0]
        if exp not in runs:
            sys.exit(f"'{exp}' is not a run in {args.repo}. Use --list to see the available names.")
        if "/" in n:
            step = n.split("/")[1]
            if step not in runs[exp]:
                sys.exit(f"step '{step}' not in run '{exp}'. Available: {sorted(runs[exp])}")
        patterns.append(f"{n}/*")

    out = pathlib.Path(args.out)
    print(f"Downloading {names} from {args.repo} -> {out}")
    snapshot_download(repo_id=args.repo, repo_type="model", allow_patterns=patterns, local_dir=str(out))

    # Verify each is servable, mirroring the guarantee push_checkpoint_to_hub.py enforces.
    print()
    bad = False
    for n in names:
        for step_dir in sorted(p for p in (out / n).rglob("params") if p.is_dir()):
            ckpt = step_dir.parent
            # rglob, not glob: asset_id may itself contain a "/" (it defaults to the
            # repo_id when a config does not override it, e.g. "aayushis196/icon_arm"
            # -> assets/aayushis196/icon_arm/norm_stats.json), so the depth varies.
            stats = list((ckpt / "assets").rglob("norm_stats.json"))
            if stats:
                asset_id = stats[0].parent.relative_to(ckpt / "assets").as_posix()
                print(f"  OK  {ckpt}   (asset_id: {asset_id})")
                cmd = f"      uv run scripts/hardware/serve_hardware_single.py --checkpoint {ckpt} --task <task>"
                # Only spell out --asset-id when it differs from serve's default, so the
                # printed command is copy-pasteable either way.
                if asset_id != SERVE_DEFAULT_ASSET_ID:
                    cmd += f" --asset-id {asset_id}"
                print(cmd)
            else:
                bad = True
                print(f"  BAD {ckpt} -- no assets/**/norm_stats.json, cannot be served")
        if not (out / n).exists():
            bad = True
            print(f"  BAD {out / n} -- nothing matched")

    if bad:
        sys.exit("\nsome checkpoints are not servable (see BAD above)")
    print("\nDone.")


if __name__ == "__main__":
    main()
