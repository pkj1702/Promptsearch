"""Generate BDDL variants for the t1 milk-vs-orange-juice [C] task.

Minimal confusion-pair scene derived from tomato_basket: the stock LIBERO-Object
floor scene reduced to just two movable objects (milk, orange_juice — near
identical carton geometry, different print) + basket. The basket keeps its
stock position (0, 0.26).

Two init layouts, emitted side by side (scene otherwise identical):
  - T1_  (zoned): the shared region (x -0.20..0.10, y -0.15..0.11)
    split along x with a dead band — milk far zone (x -0.04..0.10), OJ near
    zone (x -0.20..-0.06). Position is a fully reliable cue.
  - T1S_ (shared, used by the prompt search): both cartons sample from the SAME region
    (x -0.20..0.10, y -0.15..0.11), so position carries no identity cue.
    Min separation is enforced by the sampler's pairwise rejection
    (base_region_sampler.py: reject while center distance <= sum of
    horizontal radii): t1_objects.py inflates each carton's radius to 0.05,
    guaranteeing carton center-to-center distance > 10 cm at every reset.

Sampler subtlety (floor TableRegionSampler, ensure_object_boundary_in_range=
True): the sample interval for the object CENTER is the region shrunk by the
object's horizontal_radius (t1_objects.py: carton 0.05, basket 0.115) on each
side; a region smaller than the radius silently INVERTS the interval
(np.random.uniform with high < low) — the stock-style tiny bin_region (+-0.01)
made the basket wander +-10.5 cm that way. Hence:
  - shared layout: effective carton centers span x -0.15..0.05, y -0.10..0.06
    (25 x 16 cm), plenty for two discs of radius 0.05 (5000 retries).
  - basket jitter: bin_region is the box around (0, 0.26) inflated by
    radius + 0.05, so after shrinking the basket center jitters uniformly
    within +-5 cm of (0, 0.26) in x and y (basket radius unchanged).

Two language variants (one per graspable object) so that every evaluation
prompt gets a matching done-condition (avoids the success-inversion trap).
Prompts are deliberately short ("put milk in basket") per experiment design.

Run: .venv/bin/python t1_milk_oj/generate_bddl.py
"""

import pathlib

OUT = pathlib.Path(__file__).parent / "bddl"

OBJECTS = ["milk", "orange_juice"]

# (prefix, milk region, orange_juice region)
LAYOUTS = {
    "T1": ("(-0.04 -0.15 0.10 0.11)", "(-0.20 -0.15 -0.06 0.11)"),  # zoned (legacy)
    "T1S": ("(-0.20 -0.15 0.10 0.11)", "(-0.20 -0.15 0.10 0.11)"),  # shared
}

SCENE = """(define (problem LIBERO_Floor_Manipulation)
  (:domain robosuite)
  (:language {language})
    (:regions
      (bin_region
          (:target floor)
          (:ranges (
              (-0.165 0.095 0.165 0.425)
            )
          )
      )
      (milk_init_region
          (:target floor)
          (:ranges (
              {milk_region}
            )
          )
      )
      (orange_juice_init_region
          (:target floor)
          (:ranges (
              {orange_juice_region}
            )
          )
      )
      (contain_region
          (:target basket_1)
      )
    )

  (:fixtures
    floor - floor
  )

  (:objects
    basket_1 - basket
    milk_1 - milk
    orange_juice_1 - orange_juice
  )

  (:obj_of_interest
    {target}_1
    basket_1
  )

  (:init
    (On basket_1 floor_bin_region)
    (On milk_1 floor_milk_init_region)
    (On orange_juice_1 floor_orange_juice_init_region)
  )

  (:goal
    (And (In {target}_1 basket_1_contain_region))
  )

)
"""

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for prefix, (milk_region, oj_region) in LAYOUTS.items():
        for obj in OBJECTS:
            language = f"put {obj.replace('_', ' ')} in basket"
            name = f"{prefix}_put_{obj}_in_basket.bddl"
            (OUT / name).write_text(
                SCENE.format(
                    language=language,
                    target=obj,
                    milk_region=milk_region,
                    orange_juice_region=oj_region,
                )
            )
            print("wrote", OUT / name)
