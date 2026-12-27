"""Custom object registrations for the T5 Open-Microwave [S] task.

Registers lower_microwave / upper_microwave: clones of LIBERO's stock
articulated microwave (see generate_assets.py) whose XMLs live next to this
file, outside the libero submodule. The upper variant's geometry is z-shifted
so that placing both fixtures at the SAME zero-width table region yields a
vertical two-microwave stack. Both are used as BDDL fixtures, so the kitchen
problem loads them with joints=None (statically welded to the world) and only
the XML-internal door hinge remains — robosuite still collects that joint into
obj.joints, which is what the Open/Close predicates read (same mechanism as
stock KITCHEN_SCENE7_open_the_microwave).

Import this module before building the env (demo collection, init-state
generation, and main_single_task.py --custom-objects all do).
"""

import pathlib
import re

import numpy as np
from robosuite.models.objects import MujocoXMLObject

from libero.libero.envs.base_object import register_object

ASSETS = pathlib.Path(__file__).parent.absolute() / "assets"


class T5Microwave(MujocoXMLObject):
    def __init__(self, name, obj_name, joints=[dict(type="free", damping="0.0005")]):
        super().__init__(
            str(ASSETS / obj_name / f"{obj_name}.xml"),
            name=name,
            joints=joints,
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "_".join(
            re.sub(r"([A-Z])", r" \1", self.__class__.__name__).split()
        ).lower()
        self.rotation = (np.pi / 4, np.pi / 2)
        self.rotation_axis = "x"
        # Same door-angle thresholds as LIBERO's stock Microwave.
        self.object_properties = {
            "articulation": {
                "default_open_ranges": [-2.094, -1.3],
                "default_close_ranges": [-0.005, 0.0],
            },
            "vis_site_names": {},
        }

    def is_open(self, qpos):
        return qpos < max(self.object_properties["articulation"]["default_open_ranges"])

    def is_close(self, qpos):
        return qpos > min(
            self.object_properties["articulation"]["default_close_ranges"]
        )


@register_object
class LowerMicrowave(T5Microwave):
    def __init__(
        self,
        name="lower_microwave",
        obj_name="lower_microwave",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name, obj_name, joints)


@register_object
class UpperMicrowave(T5Microwave):
    def __init__(
        self,
        name="upper_microwave",
        obj_name="upper_microwave",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name, obj_name, joints)
