---
name: libero40-dataset-layout
description: physical-intelligence/libero is LIBERO-40; suite ranges; filtered by task string not index
metadata: 
  node_type: memory
  type: reference
  originSessionId: 9f2d5a50-de57-4c1f-a4c2-4507255687a3
---

The LeRobot dataset `physical-intelligence/libero` used by openpi pi05_libero configs is
**LIBERO-40** (the 4 eval suites × 10 tasks = 40 tasks, 1693 episodes). NOT LIBERO-90.
Confirmed via `meta/info.json` (total_tasks=40) and `meta/tasks.jsonl`.

Suite ranges are clean blocks of 10 task_index values:
- 0–9   = LIBERO-10 / long-horizon ("put X *and* put Y", multi-step)
- 10–19 = LIBERO-GOAL
- 20–29 = LIBERO-OBJECT ("pick up … place it in the basket")
- 30–39 = LIBERO-SPATIAL ("pick up the black bowl … place it on the plate")

IMPORTANT: openpi's data loader filters episodes by task **string**, not task index:
- `DataConfig.task_names_keep: tuple[str,...]` (exact-string set, takes precedence), or
- `DataConfig.task_name_filter: str` (regex over task strings).
(See `src/openpi/training/data_loader.py` ~line 155-205.) So an index-based split must be
translated to strings. `meta.tasks` is a `{task_index: task_string}` dict — get it via
`lerobot.common.datasets.lerobot_dataset.LeRobotDatasetMetadata(repo_id).tasks`.

Cached at `/data/aayushi/hf-cache/lerobot/physical-intelligence/libero/` (v2.0 format).
The existing ADMM regexes: object = `pick up .* and place it in the basket` (20–29),
spatial = `pick up the black bowl.*place it on the plate` (30–39).
