"""Task registry for the ICON xArm hardware experiments.

This module is imported by both the recorder (on the robot PC, inside the ROS 2
collection venv) and the converter (on the GPU box, inside openpi's venv), so it
must stay pure stdlib -- no numpy, no openpi, no rclpy.

The ``instruction`` string is the split key. It is what pi0.5 is conditioned on,
what gets written into the LeRobot ``task`` field, and what
``DataConfig.task_names_keep`` filters on at train time. Treat these strings as
immutable once collection starts: changing one silently splits a task in two.
"""

import dataclasses

PRETRAIN = "pretrain"
FINETUNE = "finetune"
# Standalone single-task SFT data, kept apart from the pretrain/finetune TACO splits.
KYUNGJOON = "kyungjoon"
SPLITS = (PRETRAIN, FINETUNE, KYUNGJOON)

# Wrist "home" orientation as an axis-angle (rotvec), in the robot base frame. The
# state's orientation is encoded RELATIVE to this (rotvec of R_home^-1 @ R_current),
# not absolutely: this arm parks the wrist at angle ~pi, exactly where absolute
# axis-angle flips sign (+pi*n vs -pi*n), which is noise as a model input. Referencing
# to home keeps the encoding near 0 -- like LIBERO's resting pose -- so it never hits
# the flip (measured max rotation from home is 2.09 rad, a 60 deg margin to pi).
# Computed as the mean wrist orientation of the fixed-wrist bird tasks. It MUST be
# identical in the converter and deploy_node, so both import it from here.
R_HOME_ROTVEC = (3.1384, 0.0241, 0.0008)


@dataclasses.dataclass(frozen=True)
class Task:
    # Slug used for the on-disk directory name. Keep it filesystem-safe.
    name: str
    # Language instruction fed to the policy. The split key -- see module docstring.
    instruction: str
    split: str
    num_episodes: int
    # If True, the converter zeros this task's rotation-delta ACTION dims. Set it for
    # tasks that hold the wrist FIXED if you want to force zero rotation rather than let
    # the policy learn ~0 from the demos. Left False everywhere by default so the policy
    # infers rotation per-task. The STATE orientation is always the real (relative-to-
    # home) rotvec regardless of this flag -- see build_state_actions and R_HOME_ROTVEC.
    zero_rotation: bool = False


# ---------------------------------------------------------------------------
# EDIT ME before collecting.
#
# These are placeholders inferred from the workspace photo (bin, red fruit,
# cloth) purely so the pipeline is runnable end-to-end. Replace the names and
# instructions with the real tasks, then do not touch them again.
# ---------------------------------------------------------------------------
TASKS: tuple[Task, ...] = (
    # --- pretrain: the distribution the TACO drift penalty protects ---
    # zero_rotation left False everywhere: the policy infers per-task from the demos
    # whether to rotate (birds ~0, eraser/drawer real). State rotvec is zeroed for all
    # regardless (pi-flip), so this only controls the action rotation.
    Task("pick_bird_into_bin", "pick up the red bird and place it in the black bin", PRETRAIN, 50),
    Task("pick_2birds_into_bin", "pick up the red and the green bird and place it on the black bin", PRETRAIN, 50),
    Task("put_eraser_in_mug", "put the green eraser in the red mug", PRETRAIN, 50),
    Task("put_eraser_in_bowl", "put the green eraser in the grey bowl", PRETRAIN, 50),
    Task("move_mug_left", "move the red mug to the left of the bowl", PRETRAIN, 50),  # rotates the wrist
    # --- finetune: the held-out new task(s) ---
    Task("put_cake_on_cake_tray", "put the cake on the cake tray", FINETUNE, 50),
    Task("stack_the_blocks", "put the blue blocks on the green block and the red block on top of the blue block", FINETUNE, 50),
    Task("remove_lid_and_place_bird", "remove the lid from the bin and place the red bird inside", FINETUNE, 50),
    # --- kyungjoon: standalone SFT demos, not part of the TACO pretrain/finetune sets ---
    Task("put_bird_in_basket", "put red bird in black basket", KYUNGJOON, 50),
    Task("put_bird_in_bowl", "put red bird in gray bowl", KYUNGJOON, 50),
    Task("put_apple_on_plate", "put apple on plate", KYUNGJOON, 50),
    Task("put_plum_on_plate", "put plum on plate", KYUNGJOON, 50),
    Task("put_pineapple_on_plate", "put pineapple on plate", KYUNGJOON, 50),
    Task("put_green_bell_pepper_on_plate", "put green bell pepper on plate", KYUNGJOON, 50),
    Task("put_left_cup_to_basket", "put left cup to basket", KYUNGJOON, 50),
    Task("put_left_cup_to_box", "put left cup to box", KYUNGJOON, 50),
)


def by_split(split: str) -> tuple[Task, ...]:
    return tuple(t for t in TASKS if t.split == split)


def get(name: str) -> Task:
    for t in TASKS:
        if t.name == name:
            return t
    known = ", ".join(t.name for t in TASKS)
    raise KeyError(f"unknown task {name!r}; known tasks: {known}")


def instructions_for_split(split: str) -> tuple[str, ...]:
    """The tuple to paste into ``task_names_keep`` for a train config."""
    return tuple(t.instruction for t in by_split(split))


def _validate() -> None:
    names = [t.name for t in TASKS]
    if len(set(names)) != len(names):
        raise ValueError("duplicate task name in TASKS")
    instructions = [t.instruction for t in TASKS]
    if len(set(instructions)) != len(instructions):
        raise ValueError("duplicate instruction in TASKS -- instructions are the split key and must be unique")
    for t in TASKS:
        if t.split not in SPLITS:
            raise ValueError(f"task {t.name}: split must be one of {SPLITS}, got {t.split!r}")


_validate()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Inspect the hardware task registry.")
    p.add_argument("--split", choices=list(SPLITS), help="restrict to one split")
    p.add_argument("--names-only", action="store_true", help="print bare task names (for shell loops)")
    p.add_argument("--instructions-only", action="store_true", help="print instructions (for task_names_keep)")
    a = p.parse_args()

    tasks = by_split(a.split) if a.split else TASKS
    for t in tasks:
        if a.names_only:
            print(t.name)
        elif a.instructions_only:
            print(t.instruction)
        else:
            print(f"{t.split:<8} {t.name:<24} n={t.num_episodes:<4} {t.instruction!r}")
    if not (a.names_only or a.instructions_only):
        print(f"\ntotal episodes: {sum(t.num_episodes for t in tasks)}")
