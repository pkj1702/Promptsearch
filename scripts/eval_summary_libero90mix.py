"""Re-print (and optionally rewrite) the LIBERO-90-mix 120-task breakdown for a FINISHED eval.

scripts/eval_pi05_libero90mix.sh prints this table once, at the end of a run. This script
does the same aggregation standalone from the per-suite results_<suite>.json files, so you
can re-read any old eval directory without re-running the policy — and drill into
individual tasks with --per-task.

Usage:
    # the 120-task table for one eval output dir
    uv run python scripts/eval_summary_libero90mix.py data/libero_eval/pi05_l90mix_wtaco_mugs_lr_1e-5_iter_20000

    # add the per-task breakdown (all suites)
    uv run python scripts/eval_summary_libero90mix.py <dir> --per-task

    # only tasks whose description matches a substring (case-insensitive)
    uv run python scripts/eval_summary_libero90mix.py <dir> --per-task --match "moka pot"

    # compare several runs side by side
    uv run python scripts/eval_summary_libero90mix.py data/libero_eval/run_a data/libero_eval/run_b

Read-only by default; pass --write to (re)generate summary.json in each directory with the
same content the eval script writes.
"""

from __future__ import annotations

import argparse
import json
import pathlib

# suite -> (bucket, expected number of ROWS in per_task after filtering)
#
# NOTE on libero_90: the suite has 90 tasks but only 74 unique language strings (12
# instructions repeat across scenes, e.g. "put the black bowl on the plate" in 2 scenes).
# examples/libero/main.py keys per_task by task description, so repeats overwrite each
# other and the dict can only ever hold 74 rows. The episode totals are unaffected —
# every one of the 90 tasks runs and accumulates into total_successes/total_episodes —
# so the success rates below are correct; only the per-task listing is lossy.
GROUPS: dict[str, tuple[str, int]] = {
    "libero_goal": ("pretrain117", 9),
    "libero_object": ("pretrain117", 9),
    "libero_spatial": ("pretrain117", 9),
    "libero_90": ("pretrain117", 74),
    "libero_10": ("finetune3", 3),
}


def summarize(out_base: pathlib.Path, *, per_task: bool, match: str | None, write: bool) -> dict:
    totals = {"pretrain117": [0, 0], "finetune3": [0, 0]}
    print(f"\n================  LIBERO-90-mix 120-task results  ================")
    print(f"  dir: {out_base}")
    for suite, (group, expected) in GROUPS.items():
        p = out_base / suite / f"results_{suite}.json"
        if not p.exists():
            print(f"  {suite:<16} MISSING ({p})")
            continue
        r = json.loads(p.read_text())
        s, e = r["total_successes"], r["total_episodes"]
        n_rows = len(r["per_task"])
        warn = "" if n_rows == expected else f"  !! expected {expected} rows"
        totals[group][0] += s
        totals[group][1] += e
        rate = f"{s / e:.3f}" if e else "n/a"
        print(f"  {suite:<16} {s:>4}/{e:<4}  rate={rate}  ({n_rows} rows){warn}")

        if per_task:
            rows = sorted(r["per_task"].items(), key=lambda kv: kv[1]["success_rate"])
            for name, v in rows:
                if match and match.lower() not in name.lower():
                    continue
                print(f"      {v['successes']:>3}/{v['episodes']:<3} rate={v['success_rate']:.3f}  {name}")

    print("------------------------------------------------------------------")
    summary = {}
    tot_s = tot_e = 0
    for group, (s, e) in totals.items():
        tot_s += s
        tot_e += e
        summary[group] = {"successes": s, "episodes": e, "success_rate": (s / e) if e else None}
        rate = f"{s / e:.4f}" if e else "n/a (not evaluated)"
        print(f"  {group:<12} {s:>4}/{e:<5} success_rate={rate}")
    overall = f"{tot_s / tot_e:.4f}" if tot_e else "n/a"
    print(f"  overall-120  {tot_s}/{tot_e}  success_rate={overall}")
    print("==================================================================")
    summary["overall"] = {"successes": tot_s, "episodes": tot_e,
                          "success_rate": (tot_s / tot_e) if tot_e else None}

    if write:
        (out_base / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Wrote {out_base / 'summary.json'}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="Eval output dir(s) (the LABEL dir containing libero_*/).")
    ap.add_argument("--per-task", action="store_true", help="List every task, worst success rate first.")
    ap.add_argument("--match", default=None, help="With --per-task, only show tasks containing this substring.")
    ap.add_argument("--write", action="store_true",
                    help="Rewrite summary.json in each directory (read-only by default).")
    args = ap.parse_args()

    for d in args.dirs:
        out_base = pathlib.Path(d)
        if not out_base.is_dir():
            print(f"SKIP (not a directory): {out_base}")
            continue
        summarize(out_base, per_task=args.per_task, match=args.match, write=args.write)


if __name__ == "__main__":
    main()
