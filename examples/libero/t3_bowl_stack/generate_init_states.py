"""Generate fixed evaluation init states for the T3 Bowl-Stacking [C] task.

Saves N post-reset (pre-settle) mujoco states sampled with seeds disjoint from
the demo-collection seeds (1000+). Both BDDL variants share the identical
scene/model, so the same init states serve ID (white on gray) and OOD (gray on
white) eval — the scene stays fixed and only the instruction changes.

Run: PYTHONPATH=$PWD/../../third_party/libero .venv/bin/python \
        t3_bowl_stack/generate_init_states.py
"""

import dataclasses
import pathlib
import sys

import numpy as np
import tyro

sys.path.insert(0, str(pathlib.Path(__file__).parent.absolute()))
import t3_objects  # noqa: F401  (registers plain_gray_bowl / plain_white_bowl)

from libero.libero.envs import OffScreenRenderEnv


@dataclasses.dataclass
class Args:
    bddl: str = str(pathlib.Path(__file__).parent / "bddl" / "KITCHEN_SCENE_T3_stack_white_bowl_on_gray_bowl.bddl")
    out: str = str(pathlib.Path(__file__).parent / "init_states" / "T3_eval_init_states.npy")
    num_states: int = 50
    seed_start: int = 0


def main(args: Args):
    env = OffScreenRenderEnv(bddl_file_name=args.bddl, camera_heights=128, camera_widths=128)
    states = []
    for seed in range(args.seed_start, args.seed_start + args.num_states):
        env.seed(seed)
        env.reset()
        states.append(env.get_sim_state().copy())
    env.close()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.stack(states))
    print(f"saved {len(states)} init states -> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
