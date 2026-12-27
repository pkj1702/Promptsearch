"""Author-env variants of the T5 microwaves (for the ood.mp4-matched eval).

Two differences from t5_objects.py:

1. MIRRORED assets (generate_mirrored_assets.py): the authors' microwave is
   the mirror image of the stock one — handle and hinge on swapped door sides.
   Reflecting the handle world position of the pixel-fitted stock scene across
   y matches the FK grasp centroid of their 100 demos to millimeters; no yaw
   of the unmirrored asset reproduces both the handle position and hinge side.
   The mirrored hinge axis keeps the stock qpos convention (range [-2.094, 0]),
   so all open/close logic is unchanged.

2. Door-open success threshold lowered to match the authors' demos: their
   episodes terminate with the door swept only ~0.34-0.87 rad (chord estimate
   over the 100 demos, median 0.54), far short of our stock threshold
   (|qpos| > 1.3). We use qpos < -0.4 so a policy that pulls the door a bit
   short of the demo median still counts as success.

Import this module (it imports/registers t5_objects too) before building envs
that use the KITCHEN_SCENE_T5_VIDEO_* BDDLs:
    main_single_task.py --custom-objects t5_microwave/t5_author_objects.py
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

# RLinf copy (2026-10-18): the asset XMLs under ./assets reference the stock LIBERO microwave meshes /
# textures by ABSOLUTE path into ~/RLinf/.venv/libero/libero/libero/assets (the openpi originals use a
# relative ../../../../../third_party/libero path that does not resolve from this directory).
