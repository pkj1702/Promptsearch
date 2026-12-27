"""T2ZW object registration for RLinf (copied 2026-11-05 from openpi examples/libero/t2_mug_zones/t2zw_objects.py).

Same green/red/blue mugs as t2_objects.py (assets next to this file) but with horizontal_radius
inflated 0.07 -> 0.08: LIBERO's placement sampler (Libero100TableRegionSampler,
ensure_valid_placement=True) rejects any placement whose center distance to an already-placed
object is <= the sum of both horizontal_radius values, so every accepted T2ZW scene has pairwise mug
center distance > 0.16 m even though the (wide) init zones overlap. Irrelevant for the RL episodes
themselves (each reset is overwritten by set_init_state from T2ZW_eval_init_states.npy, generated
with this same module) but required so the env can be constructed, and it keeps the registered
classes identical to the ones the init states were produced with.

Imported per env subprocess through rlinf.envs.libero.utils.import_custom_objects (file path), so
t2_objects is loaded from this directory by path too (no sys.path games / module-name collisions).
"""

import importlib.util
import pathlib
import re

_HERE = pathlib.Path(__file__).parent.absolute()
_spec = importlib.util.spec_from_file_location("rlinf_custom_objects_t2_objects", _HERE / "t2_objects.py")
t2_objects = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t2_objects)  # registers green_mug / red_mug / blue_mug (radius 0.07) first

from libero.libero.envs.base_object import OBJECTS_DICT  # noqa: E402

INFLATED_RADIUS = 0.08  # sampler rejection: pair distance > 0.08 + 0.08 = 0.16 m


def _register_inflated(base_cls):
    cls = type(
        base_cls.__name__,
        (base_cls,),
        {"horizontal_radius": property(lambda self: INFLATED_RADIUS)},
    )
    key = "_".join(re.sub(r"([A-Z0-9])", r" \1", cls.__name__).split()).lower()
    assert key in OBJECTS_DICT, f"{key} should have been registered by t2_objects"
    OBJECTS_DICT[key] = cls  # deliberate override of the 0.07-radius original
    return cls


GreenMug = _register_inflated(t2_objects.GreenMug)
RedMug = _register_inflated(t2_objects.RedMug)
BlueMug = _register_inflated(t2_objects.BlueMug)
