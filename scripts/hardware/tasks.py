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


@dataclasses.dataclass(frozen=True)
class Task:
    # Slug used for the on-disk directory name. Keep it filesystem-safe.
    name: str
    # Language instruction fed to the policy. The split key -- see module docstring.
    instruction: str
    split: str
    num_episodes: int
    # If True, the converter zeros this task's rotation dims (state rotvec + action
    # rotation delta). Set it for tasks that hold the wrist FIXED: their rotation is
    # ~0 with ~1e-5 spread, and if that were the only rotation in the dataset,
    # quantile norm would amplify the jitter into huge targets (see convert's
    # Args.zero_rotation). Leave False for tasks that genuinely rotate the wrist.
    # It is per-task on purpose: a dataset can mix fixed-wrist and rotating tasks.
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
    Task("pick_bird_into_bin", "pick up the red bird and place it in the black bin", PRETRAIN, 50, zero_rotation=True),
    Task(
        "pick_2birds_into_bin",
        "pick up the red and the green bird and place it on the black bin",
        PRETRAIN,
        50,
        zero_rotation=True,
    ),
    Task("put_eraser_in_mug", "put the green eraser in the red mug", PRETRAIN, 50),  # rotates the wrist
    Task("put_eraser_in_bowl", "put the green eraser in the grey bowl", PRETRAIN, 50),  # rotates the wrist
    Task("move_mug_left", "move the red mug to the left of the bowl", PRETRAIN, 50),  # rotates the wrist
    # --- finetune: the held-out new task(s) ---
    Task("pour from mug to bowl", "pour the coffee beans from the red mug to the grey bowl", FINETUNE, 50),
    Task("wipe_table_with_cloth", "wipe the table with the white cloth", FINETUNE, 50),
    Task("put_cloth_into_bin", "put the white cloth into the black bin", FINETUNE, 50),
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
        if t.split not in (PRETRAIN, FINETUNE):
            raise ValueError(f"task {t.name}: split must be {PRETRAIN!r} or {FINETUNE!r}, got {t.split!r}")


_validate()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Inspect the hardware task registry.")
    p.add_argument("--split", choices=[PRETRAIN, FINETUNE], help="restrict to one split")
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
