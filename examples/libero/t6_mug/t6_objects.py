"""Custom object registrations for the T6 Mug-on-Plate [S] task.

Everything in T6 is a stock LIBERO asset (porcelain_mug, plate, black_book);
the only customization is a standing variant of the black book so it matches
the paper's scene, where the book stands upright at the table's side. The stock
BlackBook samples a random x-tilt in (-pi/2, -pi/4), which topples during
settling; here the rotation is pinned to a stable upright pose.

Import this module before building the env (demo collection, init-state
generation, and main_single_task.py --custom-objects all do).
"""

import numpy as np

from libero.libero.envs.base_object import register_object
from libero.libero.envs.objects.turbosquid_objects import BlackBook


@register_object
class StandingBlackBook(BlackBook):
    def __init__(
        self,
        name="standing_black_book",
        obj_name="black_book",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name=name, obj_name=obj_name, joints=joints)
        self.rotation = (-np.pi / 2, -np.pi / 2)
        self.rotation_axis = "x"
