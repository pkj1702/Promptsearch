"""Generate fixed evaluation init states for the T2 Mug-on-Plate [C] task.

Saves N post-reset (pre-settle) mujoco states sampled with seeds disjoint from
the demo-collection seeds (1000+). All three BDDL variants share the identical
scene/model, so the same init states serve ID (green) and OOD (red/blue) eval —
matching the paper's protocol of keeping the scene fixed and changing only the
instruction.

Run: PYTHONPATH=$PWD/../../third_party/libero .venv/bin/python \
        t2_mug/generate_init_states.py
"""

import dataclasses
import importlib.util
import pathlib
import sys
from typing import Optional

import numpy as np
import tyro

sys.path.insert(0, str(pathlib.Path(__file__).parent.absolute()))
import t2_objects  # noqa: F401  (registers green/red/blue mugs)

from libero.libero.envs import OffScreenRenderEnv


@dataclasses.dataclass
class Args:
    bddl: str = str(pathlib.Path(__file__).parent / "bddl" / "LIVING_ROOM_SCENE_T2_put_green_mug_on_plate.bddl")
    out: str = str(pathlib.Path(__file__).parent / "init_states" / "T2_eval_init_states.npy")
    num_states: int = 50
    seed_start: int = 0
    # Optional .py that overrides the object registration on import (e.g.
    # t2_mug_zones/t2zw_objects.py for the inflated sampling radius). Loaded
    # after t2_objects, so its OBJECTS_DICT overrides win.
    custom_objects: Optional[str] = None


def main(args: Args):
    if args.custom_objects is not None:
        spec = importlib.util.spec_from_file_location("custom_objects", args.custom_objects)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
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
