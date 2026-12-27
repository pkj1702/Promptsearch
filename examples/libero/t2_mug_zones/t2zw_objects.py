"""T2ZW object registration: same green/red/blue mugs as t2_mug/t2_objects.py
but with horizontal_radius inflated 0.07 -> 0.08.

The LIBERO placement sampler (Libero100TableRegionSampler,
ensure_valid_placement=True) rejects any placement whose center distance to an
already-placed object is <= the sum of both horizontal_radius values, so with
0.08 + 0.08 every accepted scene has pairwise mug center distance > 0.16 m —
the T2ZW zones may overlap freely and the separation guarantee still holds at
sampling time. ensure_object_boundary_in_range=False for this scene, so the
inflated radius does NOT shrink the init zones.

Import this module (e.g. --custom-objects .../t2zw_objects.py) INSTEAD of
t2_objects for every T2ZW demo collection / init-state generation / eval run.
T2 and T2Z keep using t2_objects (radius 0.07) unchanged.
"""

import pathlib
import re
import sys

sys.path.insert(0, str((pathlib.Path(__file__).parent.parent / "t2_mug").absolute()))
import t2_objects  # noqa: E402  (registers the originals first)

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
