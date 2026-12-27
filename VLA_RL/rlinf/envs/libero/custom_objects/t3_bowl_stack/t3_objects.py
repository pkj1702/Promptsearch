"""Custom plain-colored bowls for the T3 Bowl-Stacking [C] task.

Importing this module registers plain_gray_bowl / plain_white_bowl (LIBERO already owns white_bowl) in LIBERO's object
registry so BDDL scenes can reference them. Assets live next to this file
(outside the libero submodule); robosuite resolves the relative texture/mesh
paths in each object XML against the XML's own directory.
"""

import pathlib
import re

import numpy as np
from robosuite.models.objects import MujocoXMLObject

from libero.libero.envs.base_object import register_object

ASSETS = pathlib.Path(__file__).parent.absolute() / "assets"


class T3BowlObject(MujocoXMLObject):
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
        # Same fixed upright orientation as LIBERO's GoogleScannedObject (AkitaBlackBowl).
        self.rotation = (np.pi / 2, np.pi / 2)
        self.rotation_axis = "x"
        self.object_properties = {"vis_site_names": {}}


@register_object
class PlainGrayBowl(T3BowlObject):
    def __init__(self, name="gray_bowl", obj_name="gray_bowl", joints=[dict(type="free", damping="0.0005")]):
        super().__init__(name, obj_name, joints)


@register_object
class PlainWhiteBowl(T3BowlObject):
    def __init__(self, name="white_bowl", obj_name="white_bowl", joints=[dict(type="free", damping="0.0005")]):
        super().__init__(name, obj_name, joints)

# RLinf copy (2026-11-01): verbatim copy of openpi examples/libero/t3_bowl_stack/t3_objects.py together with
# ./assets (gray_bowl, white_bowl: XML + collision obj + visual msh + texture, all referenced relatively from
# the XML's own directory, so nothing points back into openpi).
