"""Generate the two BDDL variants for the T6 Mug-on-Plate [S] task.

One shared scene (1 porcelain mug at the table center, 2 plates left/right,
1 standing black book beside the LEFT plate, inside the wrist camera's view);
the variants differ only in language + goal so each evaluation prompt gets a
matching done-condition. The mug region sits slightly toward the robot so the
book fits between it and the left plate without touching the expert's
mug-to-left-plate transport path or the plate sampling region.

Left/right follows stock LIBERO naming (e.g. SCENE5's plate_left_region):
left plate = world -y, the side that appears LEFT in the wrist image AS THE
MODEL SEES IT (LIBERO/openpi preprocessing rotates the raw render 180 degrees,
which mirrors left-right relative to the true first-person view — see
smoke_test_env.py). Equivalently: the mirror of the robot's physical left (+y).

Two placement variants per side:
  - randomized (demo collection / training): objects sample uniformly within
    the RANDOM_RANGES regions — the original T6 setup.
  - fixed (evaluation, *_fixed.bddl): every region collapses to a point, so
    both plates share the same x row (y symmetric) and the mug sits on the
    robot's center line (y=0). Plates sit 0.25 m apart center-to-center
    (plate collision radius ~0.05 m, so ~15 cm of clear table remains between
    the rims). Zero-width regions make MuJoCo error on size-0 sites, so each
    point gets a +/-0.1 mm box.

Run: .venv/bin/python t6_mug/generate_bddl.py
"""

import pathlib

OUT = pathlib.Path(__file__).parent / "bddl"

# (xmin, ymin, xmax, ymax) on the living_room_table, robosuite convention:
# +x away from the robot, +y the robot's physical left.
RANDOM_RANGES = {
    "plate_left": (0.085, -0.185, 0.135, -0.135),
    "plate_right": (0.085, 0.135, 0.135, 0.185),
    "mug_init": (-0.155, -0.025, -0.105, 0.025),
    "book_init": (-0.07, -0.24, -0.04, -0.20),
}

POINT_EPS = 0.0001  # half-width of the "fixed" point regions (MuJoCo needs >0 site size)

# Fixed eval placement. Non-plate centers match the randomized-range centers;
# plate |y| is 0.125 (0.25 m center-to-center spacing).
FIXED_CENTERS = {
    "plate_left": (0.11, -0.125),
    "plate_right": (0.11, 0.125),
    "mug_init": (-0.13, 0.0),
    "book_init": (-0.055, -0.22),
}


def fixed_ranges():
    return {
        name: (cx - POINT_EPS, cy - POINT_EPS, cx + POINT_EPS, cy + POINT_EPS)
        for name, (cx, cy) in FIXED_CENTERS.items()
    }


SCENE = """(define (problem LIBERO_Living_Room_Tabletop_Manipulation)
  (:domain robosuite)
  (:language {language})
    (:regions
      (plate_left_region
          (:target living_room_table)
          (:ranges (
              ({plate_left})
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
      (plate_right_region
          (:target living_room_table)
          (:ranges (
              ({plate_right})
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
      (mug_init_region
          (:target living_room_table)
          (:ranges (
              ({mug_init})
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
      (book_init_region
          (:target living_room_table)
          (:ranges (
              ({book_init})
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
    porcelain_mug_1 - porcelain_mug
    standing_black_book_1 - standing_black_book
    plate_1 plate_2 - plate
  )

  (:obj_of_interest
    porcelain_mug_1
    {target_plate}
  )

  (:init
    (On plate_1 living_room_table_plate_left_region)
    (On plate_2 living_room_table_plate_right_region)
    (On porcelain_mug_1 living_room_table_mug_init_region)
    (On standing_black_book_1 living_room_table_book_init_region)
  )

  (:goal
    (And (On porcelain_mug_1 {target_plate}))
  )

)
"""

def _fmt(ranges):
    return {name: " ".join(f"{v:g}" for v in vals) for name, vals in ranges.items()}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for suffix, ranges in [("", _fmt(RANDOM_RANGES)), ("_fixed", _fmt(fixed_ranges()))]:
        for side, plate in [("left", "plate_1"), ("right", "plate_2")]:
            language = f"put mug on {side} plate"
            name = f"LIVING_ROOM_SCENE_T6_put_mug_on_{side}_plate{suffix}.bddl"
            (OUT / name).write_text(SCENE.format(language=language, target_plate=plate, **ranges))
            print("wrote", OUT / name)
