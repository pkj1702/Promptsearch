"""Generate fixed evaluation init states for the t1 milk-vs-OJ task.

Saves N post-reset (pre-settle) mujoco states. Both BDDL variants share the
identical scene/model, so the same init states serve both prompts — the scene
stays fixed and only the instruction changes.

Run (from examples/libero):
    PYTHONPATH=$PWD/../../third_party/libero MUJOCO_GL=osmesa \
        .venv/bin/python t1_milk_oj/generate_init_states.py
"""

import dataclasses
import pathlib
import sys

import numpy as np
import tyro

sys.path.insert(0, str(pathlib.Path(__file__).parent.absolute()))
import t1_objects  # noqa: F401  (fixes understated horizontal_radius values)

from libero.libero.envs import OffScreenRenderEnv


@dataclasses.dataclass
class Args:
    bddl: str = str(pathlib.Path(__file__).parent / "bddl" / "T1S_put_milk_in_basket.bddl")
    out: str = str(pathlib.Path(__file__).parent / "init_states" / "T1S_eval_init_states.npy")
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
