"""Custom same-shape colored mugs for the T2 Mug-on-Plate [C] task.

Importing this module registers green_mug / red_mug / blue_mug in LIBERO's
object registry so BDDL scenes can reference them. Assets live next to this
file (outside the libero submodule); robosuite resolves the relative
texture/mesh paths in each object XML against the XML's own directory.
"""

import pathlib
import re

import numpy as np
from robosuite.models.objects import MujocoXMLObject

from libero.libero.envs.base_object import register_object

ASSETS = pathlib.Path(__file__).parent.absolute() / "assets"


class T2MugObject(MujocoXMLObject):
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
        # Same fixed upright orientation as LIBERO's PorcelainMug.
        self.rotation = (-np.pi / 2, -np.pi / 2)
        self.rotation_axis = "x"
        self.object_properties = {"vis_site_names": {}}


@register_object
class GreenMug(T2MugObject):
    def __init__(self, name="green_mug", obj_name="green_mug", joints=[dict(type="free", damping="0.0005")]):
        super().__init__(name, obj_name, joints)


@register_object
class RedMug(T2MugObject):
    def __init__(self, name="red_mug", obj_name="red_mug", joints=[dict(type="free", damping="0.0005")]):
        super().__init__(name, obj_name, joints)


@register_object
class BlueMug(T2MugObject):
    def __init__(self, name="blue_mug", obj_name="blue_mug", joints=[dict(type="free", damping="0.0005")]):
        super().__init__(name, obj_name, joints)
