"""Microwaves of the KITCHEN_SCENE_T5_VIDEO_* scenes, which follow the scene of the DeLock authors' T5 demonstrations.

Two differences from t5_objects.py:

1. Mirrored assets: handle and hinge are on swapped door sides compared with LIBERO's stock microwave. The hinge keeps the
   stock qpos convention (range [-2.094, 0]), so the open / close logic is unchanged.
2. The door counts as open at qpos < -0.4 instead of the stock threshold (|qpos| > 1.3), because the demonstrations end
   with the door swept only about 0.34-0.87 rad.

Import this module (it also registers t5_objects) before building an env from the KITCHEN_SCENE_T5_VIDEO_* BDDL files:
    main_single_task.py --args.custom-objects examples/libero/t5_microwave/t5_author_objects.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.absolute()))
from t5_objects import T5Microwave  # noqa: E402  (also registers the originals)

from libero.libero.envs.base_object import register_object  # noqa: E402

AUTHOR_OPEN_RANGES = [-2.094, -0.4]


class AuthorMicrowave(T5Microwave):
    def __init__(self, name, obj_name, joints):
        super().__init__(name, obj_name, joints)
        self.object_properties["articulation"]["default_open_ranges"] = list(AUTHOR_OPEN_RANGES)


@register_object
class AuthorLowerMicrowave(AuthorMicrowave):
    def __init__(
        self,
        name="author_lower_microwave",
        obj_name="mirrored_lower_microwave",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name, obj_name, joints)


@register_object
class AuthorUpperMicrowave(AuthorMicrowave):
    def __init__(
        self,
        name="author_upper_microwave",
        obj_name="mirrored_upper_microwave",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name, obj_name, joints)
