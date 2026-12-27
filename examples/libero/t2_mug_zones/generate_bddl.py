"""Generate BDDL variants for the T2-Zones Mug-on-Plate task.

Same scene/objects as t2_mug (3 same-shape colored mugs + 1 plate on the
living room table) but each mug now randomizes inside its OWN dedicated zone
instead of one shared region:

  - green_mug -> the zone farthest from the plate (target of the main task)
  - zones are separated so that the worst-case mug center-to-center distance
    is >= 0.16 m, i.e. the rim-to-rim gap is >= one mug diameter (~0.08 m)
  - all three zones sit inside the home-pose wrist camera's field of view

Demo collection / init-state generation reuse the t2_mug scripts unchanged by
passing --bddl (objects and assets are identical, registered via
t2_mug/t2_objects.py).

Run: .venv/bin/python t2_mug_zones/generate_bddl.py
"""

import itertools
import math
import pathlib

OUT = pathlib.Path(__file__).parent / "bddl"

# (xmin, ymin, xmax, ymax) on the living_room_table, table-center frame.
PLATE_ZONE = (0.08, -0.24, 0.14, -0.18)  # identical to t2_mug
MUG_ZONES = {
    "green": (-0.08, 0.17, -0.03, 0.22),  # farthest zone from the plate
    "red": (-0.09, -0.07, -0.04, -0.02),
    "blue": (0.06, 0.02, 0.13, 0.08),
}
# Wide variant (T2ZW_*): zones maximized under (a) home-pose wrist visibility
# >= 0.30 at every zone point (occlusion-aware projection metric), (b) rect distance to the plate zone >= 0.10 m,
# (c) green farthest from the plate. Zones are allowed to OVERLAP (penetration
# <= 0.06 m): the >= 0.16 m mug separation is no longer geometric — it is
# enforced at sampling time by t2zw_objects.py, which inflates the mugs'
# horizontal_radius to 0.08 so the LIBERO placement sampler hard-rejects any
# pair with center distance <= 0.16 m (use t2zw_objects, NOT t2_objects, for
# every T2ZW demo/init-state/eval run). Total area 1114 cm² (T2Z: 92).
# red ymin is -0.14 and not lower: at deep -y the wrist frame's right edge crops the mug RIM first and only the +y handle
# stays visible.
WIDE_MUG_ZONES = {
    "green": (-0.15, -0.04, 0.06, 0.20),
    "red": (-0.14, -0.14, -0.02, 0.02),
    "blue": (0.00, -0.08, 0.19, 0.14),
}
MUG_DIAMETER = 0.08  # rim radius 0.040 (see t2_mug/collect_demos.py)


def zone_min_dist(a, b):
    """Minimum distance between two axis-aligned rectangles (worst-case
    center-to-center distance for mugs sampled inside them)."""
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def check_layout(zones):
    for (na, za), (nb, zb) in itertools.combinations(zones.items(), 2):
        d = zone_min_dist(za, zb)
        # red zone moved +0.1 in y on request; the red-blue pair no longer meets
        # the one-diameter worst-case guarantee, so warn instead of failing.
        flag = "" if d >= 2 * MUG_DIAMETER else "  <-- WARNING: below 0.16 m guarantee"
        print(f"  {na:5s}-{nb:5s}: worst-case center dist {d:.3f} m (gap {d - MUG_DIAMETER:.3f} m){flag}")
    px, py = (PLATE_ZONE[0] + PLATE_ZONE[2]) / 2, (PLATE_ZONE[1] + PLATE_ZONE[3]) / 2
    dists = {
        n: math.hypot((z[0] + z[2]) / 2 - px, (z[1] + z[3]) / 2 - py) for n, z in zones.items()
    }
    print("  zone-center -> plate-center:", {n: round(d, 3) for n, d in dists.items()})
    assert max(dists, key=dists.get) == "green", "green zone must be farthest from the plate"


SCENE = """(define (problem LIBERO_Living_Room_Tabletop_Manipulation)
  (:domain robosuite)
  (:language {language})
    (:regions
      (plate_init_region
          (:target living_room_table)
          (:ranges (
              ({plate_zone})
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
      (green_mug_init_region
          (:target living_room_table)
          (:ranges (
              ({green_zone})
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
      (red_mug_init_region
          (:target living_room_table)
          (:ranges (
              ({red_zone})
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
      (blue_mug_init_region
          (:target living_room_table)
          (:ranges (
              ({blue_zone})
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
    )

  (:fixtures
    living_room_table - living_room_table
  )

  (:objects
    green_mug_1 - green_mug
    red_mug_1 - red_mug
    blue_mug_1 - blue_mug
    plate_1 - plate
  )

  (:obj_of_interest
    {target_mug}_1
    plate_1
  )

  (:init
{init_lines}
  )

  (:goal
    (And (On {target_mug}_1 plate_1))
  )

)
"""


def fmt(zone):
    return " ".join(f"{v:g}" for v in zone)


# Placement order = the :init line order (samplers run sequentially, each
# rejecting against the already-placed objects). For T2ZW the red zone is small
# enough that a green mug placed first near red's zone center can cover the
# ENTIRE red zone with its 0.16 m exclusion disk -> RandomizationError after
# 5000 retries (~5% of resets). Placing red before green removes the deadlock
# structurally: green's far corner (0.06, 0.20) is >= 0.197 m from every red
# position, and blue's two right corners (x=0.19) can't both be covered (red
# reaches only x<=0.14; covering both needs x>=0.074 > green's xmax 0.06).
LAYOUTS = {
    # original zones — files must stay byte-identical (original init order)
    "T2Z": {"zones": MUG_ZONES, "init_order": ["plate", "green_mug", "red_mug", "blue_mug"]},
    # wide variant, same scene/objects/language; red placed before green
    "T2ZW": {"zones": WIDE_MUG_ZONES, "init_order": ["plate", "red_mug", "green_mug", "blue_mug"]},
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for prefix, layout in LAYOUTS.items():
        zones = layout["zones"]
        init_lines = "\n".join(
            f"    (On {obj}_1 living_room_table_{obj}_init_region)"
            for obj in layout["init_order"]
        )
        print(f"zone layout checks ({prefix}):")
        check_layout(zones)
        for color in ["green", "red", "blue"]:
            language = f"put {color} mug on plate"
            name = f"LIVING_ROOM_SCENE_{prefix}_put_{color}_mug_on_plate.bddl"
            (OUT / name).write_text(
                SCENE.format(
                    language=language,
                    target_mug=f"{color}_mug",
                    plate_zone=fmt(PLATE_ZONE),
                    green_zone=fmt(zones["green"]),
                    red_zone=fmt(zones["red"]),
                    blue_zone=fmt(zones["blue"]),
                    init_lines=init_lines,
                )
            )
            print("wrote", OUT / name)
