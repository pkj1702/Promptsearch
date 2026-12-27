"""Generate randomized evaluation init states for the T6 Mug-on-Plate [S] task.

Saves N post-reset (pre-settle) mujoco states. The default BDDL is the
regular randomized variant, producing distinct object layouts for seeds
0..N-1 (disjoint from the demo-collection seeds 1000+). Pass a *_fixed BDDL
explicitly when a fixed evaluation scene is desired. The left/right BDDL
variants share the identical scene/model and initial regions, so the same init
states serve ID (left) and OOD (right) evaluation; only their language and goal
conditions differ.

Run: PYTHONPATH=$PWD/../../third_party/libero .venv/bin/python \
        t6_mug/generate_init_states.py
"""

import dataclasses
import pathlib
import sys

import numpy as np
import tyro

sys.path.insert(0, str(pathlib.Path(__file__).parent.absolute()))
import t6_objects  # noqa: F401  (registers standing_black_book)

from libero.libero.envs import OffScreenRenderEnv


@dataclasses.dataclass
class Args:
    bddl: str = str(pathlib.Path(__file__).parent / "bddl" / "LIVING_ROOM_SCENE_T6_put_mug_on_left_plate.bddl")
    out: str = str(pathlib.Path(__file__).parent / "init_states" / "T6_eval_init_states.npy")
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
