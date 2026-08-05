r"""Serve a trained ICON xArm pi0.5 checkpoint over a websocket.

Runs on whichever GPU box you like -- this one, or the robot PC's GPU. The ROS 2
client (deploy_node.py) connects with --host/--port, so the server's location is
just a flag on the client side.

It reconstructs the *exact* training config (asset_id "icon_arm_single", the
IconArm transforms, quantile norm) so the served policy normalizes identically to
how it was trained. create_trained_policy loads the norm stats from inside the
checkpoint (checkpoint/assets/icon_arm_single), so no dataset or compute_norm_stats
is needed here -- only the checkpoint directory.

Usage:

    uv run scripts/hardware/serve_hardware_single.py \
        --checkpoint checkpoints/pi05_icon_arm_single/icon_single_bird/5000 \
        --task pick_bird_into_bin --port 8000
"""

from __future__ import annotations

import dataclasses
import pathlib
import sys

import tyro

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import tasks as task_registry  # noqa: E402

from openpi.policies import policy_config as _policy_config  # noqa: E402
from openpi.serving import websocket_policy_server  # noqa: E402
from openpi.training import config as _config  # noqa: E402

BASE_CONFIG = "pi05_icon_arm_pretrain"


@dataclasses.dataclass
class Args:
    checkpoint: pathlib.Path
    """Trained checkpoint dir, e.g. checkpoints/pi05_icon_arm_single/<exp>/<step>."""
    task: str = task_registry.by_split(task_registry.PRETRAIN)[0].name
    """Task name from tasks.py; supplies the default prompt if the client omits one."""
    asset_id: str = "aayushis196/icon_arm"
    """Norm-stats slot inside the checkpoint: assets/<asset_id>/norm_stats.json.
    The icon configs do not override asset_id, so it defaults to the dataset repo_id.
    Only pass this for an older checkpoint trained under a different slot."""
    host: str = "0.0.0.0"
    port: int = 8000


def main(args: Args) -> None:
    task = task_registry.get(args.task)

    base = _config.get_config(BASE_CONFIG)
    data = dataclasses.replace(base.data, assets=_config.AssetsConfig(asset_id=args.asset_id))
    config = dataclasses.replace(base, data=data)

    if not (args.checkpoint / "params").exists() and not (args.checkpoint / "model.safetensors").exists():
        raise SystemExit(f"{args.checkpoint} does not look like a checkpoint (no params/ or model.safetensors)")

    policy = _policy_config.create_trained_policy(
        config,
        args.checkpoint,
        default_prompt=task.instruction,
    )

    print(f"serving {args.checkpoint}")
    print(f"  task      : {task.name}")
    print(f"  prompt    : {task.instruction!r}")
    print(f"  asset_id  : {args.asset_id}")
    print(f"  listening : ws://{args.host}:{args.port}")

    websocket_policy_server.WebsocketPolicyServer(
        policy,
        host=args.host,
        port=args.port,
        metadata={"task": task.name, "instruction": task.instruction},
    ).serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
