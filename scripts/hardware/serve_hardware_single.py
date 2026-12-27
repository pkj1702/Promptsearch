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

import jax.numpy as jnp  # noqa: E402

from openpi.models import tokenizer as _tokenizer  # noqa: E402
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
    lora: bool = False
    """Set for a checkpoint trained with LoRA (gemma_2b_lora / gemma_300m_lora). The base
    config is full-parameter, and loading drops params the model does not declare WITHOUT
    an error -- so a LoRA checkpoint served without this flag silently loses every adapter
    and runs as roughly the untuned base model."""
    cpg_negative_prompt: str | None = None
    """Turn on contrastive prompt guidance (DeLock CPG, same rule as VLA_RL): each denoising
    step runs under both the client's prompt (positive) and this one (negative) and the
    velocities combine as v_neg + w * (v_pos - v_neg). Pass the instruction the checkpoint
    was TRAINED on, e.g. "put the green eraser in the red mug", and send the new instruction
    as the prompt. "" is the null prompt. Roughly doubles inference time."""
    cpg_scale: float = 1.5
    """w. 1.0 reproduces plain (unguided) inference; VLA_RL used 1.5 - 3.0."""
    cpg_clip: float | None = None
    """Cap the extrapolation term at this multiple of ||v_pos||. None = plain CPG."""
    host: str = "0.0.0.0"
    port: int = 8000


def main(args: Args) -> None:
    task = task_registry.get(args.task)

    base = _config.get_config(BASE_CONFIG)
    data = dataclasses.replace(base.data, assets=_config.AssetsConfig(asset_id=args.asset_id))
    model = base.model
    if args.lora:
        model = dataclasses.replace(
            model, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        )
    config = dataclasses.replace(base, data=data, model=model)

    if not (args.checkpoint / "params").exists() and not (args.checkpoint / "model.safetensors").exists():
        raise SystemExit(f"{args.checkpoint} does not look like a checkpoint (no params/ or model.safetensors)")

    sample_kwargs = None
    if args.cpg_negative_prompt is not None:
        if model.discrete_state_input:
            # The state would be part of the prompt tokens, so the negative prompt would
            # have to be re-tokenized per request. No icon config uses this.
            raise SystemExit("--cpg-negative-prompt is not supported with discrete_state_input=True")
        # Same tokenizer and max length the positive prompt goes through (TokenizePrompt).
        neg_tokens, neg_mask = _tokenizer.PaligemmaTokenizer(model.max_token_len).tokenize(args.cpg_negative_prompt)
        sample_kwargs = {
            "neg_tokenized_prompt": jnp.asarray(neg_tokens)[None],
            "neg_tokenized_prompt_mask": jnp.asarray(neg_mask)[None],
            "guidance_scale": args.cpg_scale,
            "guidance_clip": args.cpg_clip,
        }

    policy = _policy_config.create_trained_policy(
        config,
        args.checkpoint,
        default_prompt=task.instruction,
        sample_kwargs=sample_kwargs,
    )

    print(f"serving {args.checkpoint}")
    print(f"  task      : {task.name}")
    print(f"  prompt    : {task.instruction!r}")
    print(f"  asset_id  : {args.asset_id}")
    print(f"  model     : {model.paligemma_variant} / {model.action_expert_variant}")
    if args.cpg_negative_prompt is not None:
        print(f"  CPG       : w={args.cpg_scale} clip={args.cpg_clip} negative={args.cpg_negative_prompt!r}")
    print(f"  listening : ws://{args.host}:{args.port}")

    websocket_policy_server.WebsocketPolicyServer(
        policy,
        host=args.host,
        port=args.port,
        metadata={"task": task.name, "instruction": task.instruction},
    ).serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
