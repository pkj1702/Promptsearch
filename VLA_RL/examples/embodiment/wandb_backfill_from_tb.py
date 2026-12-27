#!/usr/bin/env python
"""Backfill a wandb run from RLinf tensorboard event files (2026-10-23).

Why: after resuming training (runner.resume_dir) with WANDB_RUN_ID/WANDB_RESUME=allow, the training process attached to the
original run but its wandb-core filestream delivered nothing to the server (heartbeat frozen at init).  Tensorboard got every
scalar, so this replays those scalars into the wandb run for steps > the run's last logged step.

Usage (run from a venv with wandb + tensorboard, e.g. .venv-gr00t with USE_TF=0, and ONLY when no training process holds the run):
  python examples/embodiment/wandb_backfill_from_tb.py --run-id ui9rgldr --tb-dir logs/<date>-<cfg>/tensorboard [--tb-dir ...] [--min-step 23] [--dry-run]
"""
import argparse, glob, os
from collections import defaultdict


def read_tb(dirs):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    rows = defaultdict(dict)  # step -> {tag: value}; later dirs override earlier ones
    for d in dirs:
        ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
        for tag in ea.Tags()["scalars"]:
            for ev in ea.Scalars(tag):
                rows[ev.step][tag] = ev.value
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--entity", default="pkj1702-yonsei-university")
    ap.add_argument("--project", default="delock_cpg_rl")
    ap.add_argument("--tb-dir", action="append", required=True, help="tensorboard dir(s); later ones override earlier steps")
    ap.add_argument("--min-step", type=int, default=None, help="default: last step already in the wandb run + 1")
    ap.add_argument("--max-step", type=int, default=None, help="ignore tensorboard rows with step > this")
    ap.add_argument("--new-run", default=None, metavar="NAME",
                    help="create a NEW wandb run with this name (ignores --run-id) and log the rows into it; prints its id. "
                         "Used 2026-10-27 to build one continuous run from two tensorboard dirs (original 0-19 + resumed 20-29) "
                         "because wandb drops out-of-order steps and 'rewind' is a private-preview feature on this account.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rewind-to", type=int, default=None,
                    help="REWIND the run to this step (wandb resume_from='<id>?_step=N': history after N is discarded, "
                         "the SAME run id continues) and then log tensorboard rows with step > N. Used 2026-10-27 to continue "
                         "run l5b7xmn3 from the global_step_20 resume instead of a fresh run.")
    a = ap.parse_args()

    import wandb
    if a.new_run is not None:
        last = -1
        min_step = a.min_step if a.min_step is not None else 0
        print(f"new run {a.new_run!r}: logging steps >= {min_step}")
    else:
        api = wandb.Api()
        run = api.run(f"{a.entity}/{a.project}/{a.run_id}")
        hist = run.history(keys=["_step"], pandas=False)
        if not hist:  # the keyed query returns nothing for some runs (e.g. ones written by this script); fall back
            hist = run.history(pandas=False)
        last = max([h["_step"] for h in hist if "_step" in h]) if hist else -1
        min_step = a.min_step if a.min_step is not None else last + 1
        print(f"run {a.run_id}: state={run.state} last logged step={last} -> backfilling steps >= {min_step}")

    rows = read_tb(a.tb_dir)
    todo = sorted(s for s in rows if s >= min_step and (a.max_step is None or s <= a.max_step))
    print(f"tensorboard steps available: {sorted(rows)[:3]}..{sorted(rows)[-3:]} ; to backfill: {todo}")
    if a.dry_run or (not todo and a.rewind_to is None):
        return
    if a.new_run is not None:
        os.environ.pop("WANDB_RUN_ID", None); os.environ.pop("WANDB_RESUME", None)
        r = wandb.init(entity=a.entity, project=a.project, name=a.new_run)
        print(f"created run {r.id} ({a.new_run}); logging {len(todo)} rows")
    elif a.rewind_to is not None:
        # resume_from is mutually exclusive with WANDB_RESUME / WANDB_RUN_ID
        os.environ.pop("WANDB_RUN_ID", None); os.environ.pop("WANDB_RESUME", None)
        r = wandb.init(entity=a.entity, project=a.project, resume_from=f"{a.run_id}?_step={a.rewind_to}")
        assert r.id == a.run_id, f"rewind produced a different run id: {r.id}"
        print(f"rewound run {a.run_id} to step {a.rewind_to}; logging {len(todo)} rows")
    else:
        os.environ["WANDB_RUN_ID"] = a.run_id; os.environ["WANDB_RESUME"] = "allow"
        r = wandb.init(entity=a.entity, project=a.project, id=a.run_id, resume="allow")
        assert r.resumed, "wandb did not resume the run"
    for s in todo:
        r.log(rows[s], step=s)
    r.finish()
    print("done; verify with run.history()")


if __name__ == "__main__":
    main()
