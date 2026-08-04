#!/usr/bin/env python3
"""Push the already-converted local icon_arm dataset to a HF *dataset* repo.

Loads what ``convert_hw_to_lerobot.py`` already wrote under ``$HF_LEROBOT_HOME``
and pushes it. Kept separate from conversion so re-publishing after collecting
more rollouts doesn't require re-running the (slower) raw -> LeRobot conversion
-- just re-convert locally, then re-run this.

SAFETY: this is a shared box -- a cached HF token here may belong to someone
else. Aborts unless the logged-in HF user == --expect-user, same convention as
scripts/upload_to_hf.py.

Usage:
    export HF_LEROBOT_HOME=~/icon_arm_data/lerobot   # same value used for conversion --
                                                      # unset/wrong, and this looks locally
                                                      # under lerobot's own default cache dir,
                                                      # finds nothing, then 404s on the Hub
    uv run huggingface-cli login      # with YOUR write token first
    uv run scripts/hardware/push_dataset_to_hub.py --expect-user aayushis196 --dry-run
    uv run scripts/hardware/push_dataset_to_hub.py --expect-user aayushis196
"""

import argparse
import sys

from huggingface_hub import HfApi
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expect-user", required=True, help="abort if the logged-in HF user != this")
    p.add_argument(
        "--repo-name",
        default="aayushis196/icon_arm",
        help="dataset repo id -- must match convert_hw_to_lerobot.py's --repo-name",
    )
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--private", dest="private", action="store_true", default=True)
    vis.add_argument("--public", dest="private", action="store_false")
    p.add_argument("--dry-run", action="store_true", help="print the plan, upload nothing")
    return p.parse_args()


def main():
    args = parse_args()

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

    dataset = LeRobotDataset(args.repo_name)
    print(
        f"{args.repo_name}: {dataset.num_episodes} episode(s), {dataset.num_frames} frames "
        f"-> {args.repo_name}  (private={args.private})"
    )
    if args.dry_run:
        print("\n--dry-run: nothing uploaded.")
        return

    dataset.push_to_hub(tags=["icon_arm", "xarm7"], private=args.private, push_videos=True, license="apache-2.0")
    print("DONE.")


if __name__ == "__main__":
    main()
