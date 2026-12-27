# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utils for evaluating policies in LIBERO simulation environments."""

import math
import os
from typing import Union

import numpy as np


def get_libero_type() -> str:
    """
    Returns the type of LIBERO, which can be "standard", "pro", or "plus".
    """
    return os.environ.get("LIBERO_TYPE", "standard").lower()


libero_type = get_libero_type()

CUSTOM_LIBERO_GOAL_INIT_STATES_FILE = (
    "open_the_middle_drawer_of_the_cabinet.pruned_init"
)

CUSTOM_LIBERO_GOAL_TASK_SPECS = (
    {
        "suite_name": "libero_goal_bottom_drawer",
        "name": "open_the_bottom_drawer_of_the_cabinet",
        "language": "open the bottom drawer of the cabinet",
        "bddl_file": "open_the_bottom_drawer_of_the_cabinet.bddl",
    },
    {
        "suite_name": "libero_goal_top_drawer_cream_cheese",
        "name": "open_the_top_drawer_and_put_the_cream_cheese_inside",
        "language": (
            "open the top layer of the drawer and put the cream cheese inside"
        ),
        "bddl_file": "open_the_top_drawer_and_put_the_cream_cheese_inside.bddl",
    },
    {
        "suite_name": "libero_goal_cream_cheese_stove_front",
        "name": "push_the_cream_cheese_to_the_front_of_the_stove",
        "language": "push the cream cheese to the front of the stove",
        "bddl_file": "push_the_cream_cheese_to_the_front_of_the_stove.bddl",
    },
    {
        "suite_name": "libero_goal_wine_bottle_on_plate",
        "name": "put_the_wine_bottle_on_the_plate",
        "language": "put the wine bottle on the plate",
        "bddl_file": "put_the_wine_bottle_on_the_plate.bddl",
    },
    {
        "suite_name": "libero_goal_plate_on_stove",
        "name": "put_the_plate_on_the_stove",
        "language": "put the plate on the stove",
        "bddl_file": "put_the_plate_on_the_stove.bddl",
    },
    {
        "suite_name": "libero_goal_plate_on_top_drawer",
        "name": "put_the_plate_on_the_top_of_the_drawer",
        "language": "put the plate on the top of the drawer",
        "bddl_file": "put_the_plate_on_the_top_of_the_drawer.bddl",
    },
    {
        "suite_name": "libero_goal_wine_bottle_in_bowl",
        "name": "put_the_wine_bottle_in_the_bowl",
        "language": "put the wine bottle in the bowl",
        "bddl_file": "put_the_wine_bottle_in_the_bowl.bddl",
    },
    {
        "suite_name": "libero_goal_cream_cheese_on_rack",
        "name": "put_the_cream_cheese_on_the_rack",
        "language": "put the cream cheese on the rack",
        "bddl_file": "put_the_cream_cheese_on_the_rack.bddl",
    },
    {
        "suite_name": "libero_goal_turn_off_stove",
        "name": "turn_off_the_stove",
        "language": "turn off the stove",
        "bddl_file": "turn_off_the_stove.bddl",
    },
)

_LIBERO_ENV_DIR = os.path.dirname(os.path.abspath(__file__))

# Tasks copied from openpi/examples/libero (DeLock paper tasks). Unlike the libero_goal variants
# above they carry their own init-state file (a .npy array saved by openpi's
# generate_init_states.py, one row per init state) and, if needed, a module that registers
# custom LIBERO objects (must be imported in every process that builds the env).
CUSTOM_LIBERO_EXTRA_TASK_SPECS = (
    {
        # T6: one white porcelain mug, two plates, standing black book; goal = mug on the
        # right plate (plate_2). openpi: examples/libero/t6_mug/, init state 55 used for RL.
        "suite_name": "libero_t6_mug_right_plate",
        "name": "put_white_mug_on_right_plate",
        "language": "put white mug on right plate",
        "problem_folder": "t6_mug",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR,
            "bddl_files",
            "t6_mug",
            "LIVING_ROOM_SCENE_T6_put_mug_on_right_plate.bddl",
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR, "init_states", "t6_mug", "T6_eval_init_states.npy"
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t6_objects.py"
        ),
    },
    {
        # T6 in-distribution task: same scene / init states, goal = mug on the LEFT plate (plate_1).
        # Language = the exact prompt of the checkpoint's training set. The RL checkpoints derive from
        # config pi05_libero_1mug2plates_black_book_wrist (dataset kyungjoon/1mug2plates_task_black_book,
        # meta/tasks.jsonl: "put white mug on left plate"); the older libero_t6_mug_left_plate dataset
        # used "put mug on left plate" and is NOT the one these checkpoints were trained on.
        "suite_name": "libero_t6_mug_left_plate",
        "name": "put_white_mug_on_left_plate",
        "language": "put white mug on left plate",
        "problem_folder": "t6_mug",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR,
            "bddl_files",
            "t6_mug",
            "LIVING_ROOM_SCENE_T6_put_mug_on_left_plate.bddl",
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR, "init_states", "t6_mug", "T6_eval_init_states.npy"
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t6_objects.py"
        ),
    },
    {
        # T5 (authors' ood.mp4 scene): mirrored lower+upper microwave stack + stove; goal = open the
        # UPPER microwave (OOD — the checkpoints were trained on "open lower microwave"). Files come
        # from openpi examples/libero/t5_microwave (KITCHEN_SCENE_T5_VIDEO_* BDDL, author objects with
        # door-open threshold qpos < -0.4, T5_video_eval_init_states.npy; init state 0 = prompt-search/RL
        # state). Requires env `state_convention: author_joint` (7 joint qpos + 1 finger qpos).
        "suite_name": "libero_t5_upper_microwave",
        "name": "open_upper_microwave",
        "language": "open upper microwave",
        "problem_folder": "t5_microwave",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR,
            "bddl_files",
            "t5_microwave",
            "KITCHEN_SCENE_T5_VIDEO_open_upper_microwave.bddl",
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR,
            "init_states",
            "t5_microwave",
            "T5_video_eval_init_states.npy",
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t5_microwave", "t5_author_objects.py"
        ),
    },
    {
        # T5 in-distribution task: same scene / init states, goal = open the LOWER microwave
        # (language = the checkpoints' training instruction).
        "suite_name": "libero_t5_lower_microwave",
        "name": "open_lower_microwave",
        "language": "open lower microwave",
        "problem_folder": "t5_microwave",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR,
            "bddl_files",
            "t5_microwave",
            "KITCHEN_SCENE_T5_VIDEO_open_lower_microwave.bddl",
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR,
            "init_states",
            "t5_microwave",
            "T5_video_eval_init_states.npy",
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t5_microwave", "t5_author_objects.py"
        ),
    },
    {
        # T3 Bowl-Stacking (role reversal), OOD direction: plain gray bowl stacked onto the plain white
        # bowl (the checkpoints were trained on "stack white bowl on gray bowl"). Files copied 2026-11-01
        # from openpi examples/libero/t3_bowl_stack (KITCHEN_SCENE_T3_* BDDL, custom plain_gray_bowl /
        # plain_white_bowl objects with their own assets, T3_eval_init_states.npy with 50 states; init
        # state 12 = prompt-search / RL state). Two-view checkpoint, default eef state convention.
        "suite_name": "libero_t3_gray_bowl_on_white",
        "name": "stack_gray_bowl_on_white_bowl",
        "language": "stack gray bowl on white bowl",
        "problem_folder": "t3_bowl_stack",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR,
            "bddl_files",
            "t3_bowl_stack",
            "KITCHEN_SCENE_T3_stack_gray_bowl_on_white_bowl.bddl",
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR, "init_states", "t3_bowl_stack", "T3_eval_init_states.npy"
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t3_bowl_stack", "t3_objects.py"
        ),
    },
    {
        # T3 in-distribution direction: same scene / init states, goal = white bowl on the gray bowl
        # (language = the checkpoints' training instruction).
        "suite_name": "libero_t3_white_bowl_on_gray",
        "name": "stack_white_bowl_on_gray_bowl",
        "language": "stack white bowl on gray bowl",
        "problem_folder": "t3_bowl_stack",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR,
            "bddl_files",
            "t3_bowl_stack",
            "KITCHEN_SCENE_T3_stack_white_bowl_on_gray_bowl.bddl",
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR, "init_states", "t3_bowl_stack", "T3_eval_init_states.npy"
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t3_bowl_stack", "t3_objects.py"
        ),
    },
    {
        # T1S milk-vs-orange-juice basket scene, OOD direction: put the MILK carton in the basket (the
        # checkpoints were trained on "put orange juice in basket"). Files copied 2026-11-02 from openpi
        # examples/libero/t1_milk_oj (T1S_* BDDL, T1S_eval_init_states.npy with 51 states; init state 21 =
        # prompt-search / RL state). t1_objects.py only patches horizontal_radius of LIBERO's built-in
        # Milk / OrangeJuice / Basket (no extra assets). Two-view checkpoint, default eef state convention.
        "suite_name": "libero_t1s_milk_in_basket",
        "name": "put_milk_in_basket",
        "language": "put milk in basket",
        "problem_folder": "t1s_milk_basket",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR, "bddl_files", "t1s_milk_basket", "T1S_put_milk_in_basket.bddl"
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR, "init_states", "t1s_milk_basket", "T1S_eval_init_states.npy"
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t1s_milk_basket", "t1_objects.py"
        ),
    },
    {
        # T1S in-distribution direction: same scene / init states, goal = orange juice in the basket
        # (language = the checkpoints' training instruction).
        "suite_name": "libero_t1s_orange_juice_in_basket",
        "name": "put_orange_juice_in_basket",
        "language": "put orange juice in basket",
        "problem_folder": "t1s_milk_basket",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR, "bddl_files", "t1s_milk_basket", "T1S_put_orange_juice_in_basket.bddl"
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR, "init_states", "t1s_milk_basket", "T1S_eval_init_states.npy"
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t1s_milk_basket", "t1_objects.py"
        ),
    },
    {
        # T2ZW (wide-zone 3-mug scene: green/red/blue mug + plate), OOD direction: put the RED mug on
        # the plate (the checkpoints were trained on "put green mug on plate"). Files copied 2026-11-05
        # from openpi examples/libero/t2_mug_zones (LIVING_ROOM_SCENE_T2ZW_* BDDL, T2ZW_eval_init_states.npy
        # with 50 states; init state 3 = prompt-search / RL state) and t2_mug (mug assets). t2zw_objects.py
        # registers the mugs with horizontal_radius 0.08 (the module the init states were generated with).
        # Two-view checkpoint, default eef state convention (prompt search ran without --author-obs).
        "suite_name": "libero_t2zw_red_mug_on_plate",
        "name": "put_red_mug_on_plate",
        "language": "put red mug on plate",
        "problem_folder": "t2zw_mug",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR, "bddl_files", "t2zw_mug", "LIVING_ROOM_SCENE_T2ZW_put_red_mug_on_plate.bddl"
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR, "init_states", "t2zw_mug", "T2ZW_eval_init_states.npy"
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t2zw_mug", "t2zw_objects.py"
        ),
    },
    {
        # T2ZW in-distribution direction: same scene / init states, goal = GREEN mug on the plate
        # (language = the checkpoints' training instruction).
        "suite_name": "libero_t2zw_green_mug_on_plate",
        "name": "put_green_mug_on_plate",
        "language": "put green mug on plate",
        "problem_folder": "t2zw_mug",
        "bddl_file": os.path.join(
            _LIBERO_ENV_DIR, "bddl_files", "t2zw_mug", "LIVING_ROOM_SCENE_T2ZW_put_green_mug_on_plate.bddl"
        ),
        "init_states_file": os.path.join(
            _LIBERO_ENV_DIR, "init_states", "t2zw_mug", "T2ZW_eval_init_states.npy"
        ),
        "custom_objects": os.path.join(
            _LIBERO_ENV_DIR, "custom_objects", "t2zw_mug", "t2zw_objects.py"
        ),
    },
)

CUSTOM_LIBERO_GOAL_SUITE_SPECS = {
    "libero_goal_custom": CUSTOM_LIBERO_GOAL_TASK_SPECS,
    **{
        task_spec["suite_name"]: (task_spec,)
        for task_spec in CUSTOM_LIBERO_GOAL_TASK_SPECS
    },
    **{
        task_spec["suite_name"]: (task_spec,)
        for task_spec in CUSTOM_LIBERO_EXTRA_TASK_SPECS
    },
}

# bddl file path -> python file registering the custom objects it needs (see env_fn in
# libero_env.py, which imports it inside each env subprocess).
CUSTOM_OBJECTS_BY_BDDL = {
    task_spec["bddl_file"]: task_spec["custom_objects"]
    for task_spec in CUSTOM_LIBERO_EXTRA_TASK_SPECS
    if task_spec.get("custom_objects")
}


def get_custom_objects_module(bddl_file_path):
    """Return the custom-objects .py path registered for this bddl file, or None."""
    return CUSTOM_OBJECTS_BY_BDDL.get(os.path.abspath(bddl_file_path))


_IMPORTED_CUSTOM_OBJECTS = {}


def import_custom_objects(module_path):
    """Import a custom-objects module by file path (registers objects with LIBERO).

    Idempotent per process: LIBERO's register_object asserts on duplicate names, and the
    same env subprocess builds the env again on every reconfigure.
    """
    import importlib.util

    module_path = os.path.abspath(module_path)
    if module_path in _IMPORTED_CUSTOM_OBJECTS:
        return _IMPORTED_CUSTOM_OBJECTS[module_path]
    name = "rlinf_custom_objects_" + os.path.splitext(os.path.basename(module_path))[0]
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _IMPORTED_CUSTOM_OBJECTS[module_path] = module
    return module

if libero_type == "pro":
    try:
        import liberopro.liberopro.benchmark as benchmark
        from liberopro.liberopro.benchmark import Benchmark
    except ImportError:
        print(
            "[Utils] Warning: LIBERO_TYPE=pro but 'liberopro' not found. Falling back to 'libero'."
        )
        import libero.libero.benchmark as benchmark
        from libero.libero.benchmark import Benchmark

elif libero_type == "plus":
    try:
        import liberoplus.liberoplus.benchmark as benchmark
        from liberoplus.liberoplus.benchmark import Benchmark
    except ImportError:
        print(
            "[Utils] Warning: LIBERO_TYPE=plus but 'liberoplus' not found. Falling back to 'libero'."
        )
        import libero.libero.benchmark as benchmark
        from libero.libero.benchmark import Benchmark

else:
    try:
        import libero.libero.benchmark as benchmark
        from libero.libero.benchmark import Benchmark
    except ImportError:
        try:
            import liberopro.liberopro.benchmark as benchmark
            from liberopro.liberopro.benchmark import Benchmark
        except ImportError:
            try:
                import liberoplus.liberoplus.benchmark as benchmark
                from liberoplus.liberoplus.benchmark import Benchmark
            except ImportError:
                raise ImportError(
                    "No valid LIBERO package (libero, liberopro, or liberoplus) found."
                )


def get_libero_image(obs: dict[str, np.ndarray]) -> np.ndarray:
    """
    Extracts image from observations and preprocesses it.

    Args:
        obs: Observation dictionary from LIBERO environment

    Returns:
        Preprocessed image as numpy array
    """
    img = obs["agentview_image"]
    img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    return img


def get_libero_wrist_image(
    obs: dict[str, np.ndarray], resize_size: Union[int, tuple[int, int]] = 224
) -> np.ndarray:
    """
    Extracts wrist camera image from observations and preprocesses it.

    Args:
        obs: Observation dictionary from LIBERO environment
        resize_size: Target size for resizing

    Returns:
        Preprocessed wrist camera image as numpy array
    """
    img = obs["robot0_eye_in_hand_image"]
    img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    return img


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def get_benchmark_overridden(benchmark_name) -> Benchmark:
    """
    Return the Benchmark class for a given name.
    For "libero_130": return a dynamically aggregated class from all suites.
    For others: delegate to the original LIBERO get_benchmark.

    Args:
        benchmark_name: Name of the benchmark to get

    Returns:
        Benchmark class
    """
    name = str(benchmark_name).lower()
    custom_libero_goal_cls = _get_custom_libero_goal_benchmark(name)
    if custom_libero_goal_cls is not None:
        return custom_libero_goal_cls

    if name != "libero_130":
        return benchmark.get_benchmark(benchmark_name)

    libero_cls = benchmark.BENCHMARK_MAPPING.get("libero_130", None)
    if libero_cls is not None:
        return libero_cls

    # Build aggregated task map once, preserving order and de-duplicating by task name
    aggregated_task_map: dict[str, benchmark.Task] = {}
    suites = getattr(benchmark, "libero_suites", [])
    for suite_name in suites:
        suite_map = benchmark.task_maps.get(suite_name, {})
        for task_name, task in suite_map.items():
            if task_name not in aggregated_task_map:
                aggregated_task_map[task_name] = task

    class LIBERO_ALL(Benchmark):
        def __init__(self, task_order_index=0):
            super().__init__(task_order_index=task_order_index)
            self.name = "libero_130"
            self._make_benchmark()

        def _make_benchmark(self):
            tasks = list(aggregated_task_map.values())
            self.tasks = tasks
            self.n_tasks = len(self.tasks)

    # Register for discoverability/help
    benchmark.BENCHMARK_MAPPING["libero_130"] = LIBERO_ALL
    return LIBERO_ALL


def _get_custom_libero_goal_benchmark(name):
    task_specs = CUSTOM_LIBERO_GOAL_SUITE_SPECS.get(name)
    if task_specs is None:
        return None

    libero_cls = benchmark.BENCHMARK_MAPPING.get(name, None)
    if libero_cls is not None:
        return libero_cls

    bddl_dir = os.path.join(os.path.dirname(__file__), "bddl_files", "libero_goal")
    tasks = [
        benchmark.Task(
            name=task_spec["name"],
            language=task_spec["language"],
            problem="Libero",
            problem_folder=task_spec.get("problem_folder", "libero_goal"),
            # os.path.join keeps an absolute bddl_file as-is.
            bddl_file=os.path.join(bddl_dir, task_spec["bddl_file"]),
            init_states_file=task_spec.get(
                "init_states_file", CUSTOM_LIBERO_GOAL_INIT_STATES_FILE
            ),
        )
        for task_spec in task_specs
    ]

    class LIBERO_GOAL_CUSTOM(Benchmark):
        def __init__(self, task_order_index=0):
            super().__init__(task_order_index=task_order_index)
            self.name = name
            self.tasks = tasks
            self.n_tasks = len(self.tasks)

        def get_task_init_states(self, i):
            init_states_path = os.path.join(
                benchmark.get_libero_path("init_states"),
                self.tasks[i].problem_folder,
                self.tasks[i].init_states_file,
            )
            if init_states_path.endswith(".npy"):
                # openpi-style init states: np.ndarray [num_states, state_dim]
                return np.load(init_states_path)
            try:
                return benchmark.torch.load(init_states_path, weights_only=False)
            except TypeError:
                return benchmark.torch.load(init_states_path)

    LIBERO_GOAL_CUSTOM.__name__ = name.upper()
    benchmark.BENCHMARK_MAPPING[name] = LIBERO_GOAL_CUSTOM
    return LIBERO_GOAL_CUSTOM
