"""Fix understated horizontal_radius values for the t1 milk-vs-OJ scene objects.

Same fix as tomato_basket/tb_objects.py (see there for the full story): stock
assets declare horizontal_radius 0.025-0.03 while the true collision footprints
are larger, letting the shared-region sampler spawn objects interpenetrating.
Milk and orange_juice have byte-identical collision box sizes (mirrored
placement), so they share the measured milk radius.

The carton radius is deliberately inflated beyond the measured footprint
(0.042): the sampler rejects a placement while the center distance to any
already-placed object is <= the sum of horizontal radii, so 0.05 per carton
guarantees milk/OJ center-to-center separation > 10 cm at every reset — the
separation rule of the T1S shared-region layout (2026-08-17). Side effects:
region boundaries shrink by the same 0.05 (see generate_bddl.py) and cartons
keep >= 16.5 cm from the basket center.

Import this module (for its side effect) before building the env.
"""

from libero.libero.envs.objects import google_scanned_objects, hope_objects

SAFE_RADII = {
    hope_objects.Milk: 0.05,
    hope_objects.OrangeJuice: 0.05,
    google_scanned_objects.Basket: 0.115,
}

for _cls, _r in SAFE_RADII.items():
    _cls.horizontal_radius = property(lambda self, _r=_r: _r)

# RLinf note (2026-11-02): verbatim copy of ~/openpi/examples/libero/t1_milk_oj/t1_objects.py; imported per env subprocess via
# rlinf.envs.libero.utils.import_custom_objects (CUSTOM_OBJECTS_BY_BDDL) before the T1S env is built. Patches LIBERO built-in objects only (no assets).
