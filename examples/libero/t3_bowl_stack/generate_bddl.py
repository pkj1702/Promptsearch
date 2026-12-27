"""Generate the two BDDL variants for the T3 Bowl-Stacking [C] (role reversal) task.

One shared scene on the stock kitchen table: two same-shape bowls (gray /
white) sharing one init region, plus a wooden drawer cabinet on the side
(same placement as libero_90 KITCHEN_SCENE1) so the scene is not trivially
empty. The variants differ only in language + goal so each evaluation prompt
gets a matching done-condition (avoids the success-inversion trap).

  train : stack white bowl on gray bowl   -> goal On(white_bowl_1, gray_bowl_1)
  novel : stack gray bowl on white bowl   -> goal On(gray_bowl_1, white_bowl_1)

Run: .venv/bin/python t3_bowl_stack/generate_bddl.py
"""

import pathlib

OUT = pathlib.Path(__file__).parent / "bddl"

# Bowls share one init region (sampler resolves collisions), so color, not
# location, is the only reliable cue for which bowl is source vs. target.
# Region is 0.20 x 0.30 m. Its y_min (-0.03) keeps every bowl rim (r=0.053)
# >= 10 cm away from the cabinet drawer fronts at y=-0.183. x is shifted 10 cm
# toward the robot (x_max 0.00): a +y rim grasp at x=+0.05, y=0.27+0.045 fully
# extends the Panda elbow (joint 4 at its limit) and the OSC controller then
# cannot pull the arm back (singular direction); at x<=0.00 the elbow keeps
# >1.2 rad of margin.
SCENE = """(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:domain robosuite)
  (:language {language})
    (:regions
      (wooden_cabinet_init_region
          (:target kitchen_table)
          (:ranges (
              (-0.01 -0.31 0.01 -0.29)
            )
          )
          (:yaw_rotation (
              (3.141592653589793 3.141592653589793)
            )
          )
      )
      (bowl_init_region
          (:target kitchen_table)
          (:ranges (
              (-0.20 -0.03 0.00 0.27)
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
      (top_side
          (:target wooden_cabinet_1)
      )
      (top_region
          (:target wooden_cabinet_1)
      )
      (middle_region
          (:target wooden_cabinet_1)
      )
      (bottom_region
          (:target wooden_cabinet_1)
      )
    )

  (:fixtures
    kitchen_table - kitchen_table
    wooden_cabinet_1 - wooden_cabinet
  )

  (:objects
    gray_bowl_1 - plain_gray_bowl
    white_bowl_1 - plain_white_bowl
  )

  (:obj_of_interest
    {source}_1
    {target}_1
  )

  (:init
    (On gray_bowl_1 kitchen_table_bowl_init_region)
    (On white_bowl_1 kitchen_table_bowl_init_region)
    (On wooden_cabinet_1 kitchen_table_wooden_cabinet_init_region)
  )

  (:goal
    (And (On {source}_1 {target}_1))
  )

)
"""

VARIANTS = [
    ("white_bowl", "gray_bowl"),  # training prompt
    ("gray_bowl", "white_bowl"),  # novel (OOD) prompt
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for source, target in VARIANTS:
        s, t = source.replace("_bowl", ""), target.replace("_bowl", "")
        language = f"stack {s} bowl on {t} bowl".replace("_", " ")
        name = f"KITCHEN_SCENE_T3_stack_{s}_bowl_on_{t}_bowl.bddl"
        (OUT / name).write_text(SCENE.format(language=language, source=source, target=target))
        print("wrote", OUT / name)
