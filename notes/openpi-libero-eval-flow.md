---
name: openpi-libero-eval-flow
description: How LIBERO success-rate eval works in openpi (policy server + sim client) + the split-aware driver and summary scripts
metadata: 
  node_type: memory
  type: reference
  originSessionId: 9f2d5a50-de57-4c1f-a4c2-4507255687a3
---

LIBERO eval = two processes:
1. **Policy server**: `scripts/serve_policy.py --port P --env LIBERO policy:checkpoint
   --policy.config <cfg> --policy.dir <ckpt_dir>` — loads params from `<ckpt_dir>/params`
   via `create_trained_policy(get_config(cfg), dir)`. Config supplies transforms + norm
   stats; trained-ckpt dirs carry their own `assets/.../norm_stats.json`. Run with
   `XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 CUDA_VISIBLE_DEVICES=N`.
2. **Sim client**: `examples/libero/main.py --args.task-suite-name <suite>
   --args.num-trials-per-task T --args.port P --args.video-out-path <out>` with
   `MUJOCO_GL=egl`, `examples/libero/.venv`, `PYTHONPATH+=third_party/libero`.
   Suites: `libero_spatial libero_object libero_goal libero_10` (10 tasks each). Writes
   `results_<suite>.json` (per_task keyed by LANGUAGE STRING → {successes, episodes, success_rate}).

**Driver built this session — `scripts/eval_pi05_libero40.sh <config> <ckpt_dir>`** (the
one to use here; the old `eval_*_checkpoints.sh` hardcode a different machine's paths).
Env knobs: `GPU PORT TRIALS LABEL OUT_ROOT` and `EVAL_SET=all|pretrain|holdout`
`SPLIT_SEED=7 TASKS_PER_SUITE=8`. Serves the ckpt, runs all 4 suites, kills server,
writes `<OUT_ROOT>/<LABEL>/<suite>/results_<suite>.json` + `summary.json`. When
`EVAL_SET!=all` it derives `keep_languages.json` from the split module and main.py
restricts to those task languages.

**Split source of truth — `scripts/libero_task_split.py`**: `sample_pretrain_tasks(n,seed)`,
`task_index_to_string`, `task_strings_for_ids`. CRITICAL: the benchmark's per-suite
`task_id` is a PERMUTATION of the LeRobot dataset `task_index`, so splits must cross the
train↔eval boundary as LANGUAGE STRINGS, never raw indices (see [[libero40-dataset-layout]]).

**Summary — `scripts/eval_pi05_holdout` analyzer `scripts/eval_summary_pi05_holdout.py
<run_dir> --split-seed 7`**: reads the 4 results files, maps each per_task language →
dataset task_index, buckets into PRETRAIN/HOLDOUT, prints per-task/per-suite/overall + Δ.
pi0.5 analog of the smolvla `scripts/eval_summary_holdout.py` (which instead reads a single
`eval_info.json` keyed by (task_group, env task_id) and needs a tasks.parquet remap).

Run everything with the /data env vars from [[project-data-paths-root-disk]]. Results so
far in [[pi05-libero-eval-results]]. pi05_base zero-shot on LIBERO = 0% (norm stats from
the official pi05_libero asset); the LIBERO-finetuned `pi05_libero` asset is the SOTA one (96.9%).
