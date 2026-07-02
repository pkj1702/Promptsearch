"""Backfill a hparams.json into EXISTING checkpoint run dirs by reconstructing from the
exp_name + script defaults.

These are RECONSTRUCTIONS, not the original runtime args (the training scripts only started
writing authoritative hparams.json going forward). Each file is marked `"_backfilled": true`
with `_caveats` listing any field that could not be recovered for certain. Will not overwrite
an authoritative hparams.json (one without `_backfilled`).

Usage:
    uv run python scripts/backfill_hparams.py            # writes into each run dir
    uv run python scripts/backfill_hparams.py --dry-run  # print, write nothing
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import time

CKPT_BASE = pathlib.Path("/data/aayushi/checkpoints/pi05_libero_taco")
PRETRAIN_CKPT = "/data/aayushi/checkpoints/pi05_libero_taco/pi05_bc_pretrain_32of40_seed7_lr1e-5/15000/params"


def max_ckpt_step(run: pathlib.Path) -> int | None:
    steps = [int(p.name) for p in run.iterdir() if p.is_dir() and p.name.isdigit()]
    return max(steps) if steps else None


def reconstruct(name: str, run: pathlib.Path) -> dict:
    cav: list[str] = []
    h: dict = {"exp_name": name, "_backfilled": True,
               "_source": "reconstructed from exp_name + script defaults — NOT the original runtime args"}

    def grab(pat, cast=str, default=None):
        m = re.search(pat, name)
        return cast(m.group(1)) if m else default

    seed = grab(r"seed(\d+)", int)
    lr = grab(r"lr([0-9.eE+-]+?)(?:_|$)")
    steps_k = grab(r"_(\d+)k(?:_|$)", int)
    rho = grab(r"rho([0-9_]+)")
    lam = grab(r"lam([0-9_]+)")
    alpha = grab(r"_a([0-9.]+)(?:_|$)")
    task_m = re.search(r"task(\d+)", name)

    def und(x):  # "0_02" -> 0.02
        return float(x.replace("_", ".")) if x is not None else None

    # mode / script
    if "soup" in name:
        h["mode"] = "linear_merge"; h["script"] = "merge_checkpoints_linear.py"
        h["alpha"] = float(alpha) if alpha else None
        h["sft_ckpt"] = "pi05_bc_holdout8_seed7_lr1e-5_10k/9999 (inferred from 'bc9999')"
        h["pretrained_ckpt"] = "pi05_bc_pretrain_32of40_seed7_lr1e-5/15000 (inferred from 'pre15k')"
        cav.append("merge inputs inferred from name tokens bc9999/pre15k")
        h["_caveats"] = cav
        return h
    if "l2qkv" in name:
        h["mode"] = "l2_finetune"; h["script"] = "train_pi05_l2qkv.py"
    elif "wtaco" in name:
        h["mode"] = "weighted_taco"; h["script"] = "train_pi05_weighted_taco.py"
    elif "bc_pretrain" in name or "pretrain" in name:
        h["mode"] = "pretrain"; h["script"] = "train_pi05_taco.py"
    elif name.startswith("pi05_taco") or "_taco_" in name:
        h["mode"] = "taco_finetune"; h["script"] = "train_pi05_taco.py"
    elif "bc_" in name:
        h["mode"] = "bc_finetune"; h["script"] = "train_pi05_taco.py"
    else:
        h["mode"] = "unknown"; cav.append("could not infer mode from name")

    # task scope
    if "32of40" in name or h["mode"] == "pretrain":
        h["task_scope"] = "32 pretrain tasks (8/suite)"; h["finetune_task_ids"] = None
    elif task_m:
        h["finetune_task_ids"] = [int(task_m.group(1))]; h["task_scope"] = f"single task {task_m.group(1)}"
    elif "holdout8" in name:
        h["finetune_task_ids"] = None; h["task_scope"] = "8 holdout tasks (seed split)"
    else:
        h["task_scope"] = "unknown"; cav.append("could not infer task scope")

    h["split_seed"] = seed if seed is not None else 7
    if seed is None: cav.append("split_seed not in name; assumed 7")
    h["tasks_per_suite"] = 8
    h["lr"] = lr
    if lr is None: cav.append("lr not parsed from name")

    if h["mode"] == "taco_finetune":
        h["rho"] = und(rho)
        h["dual_period"] = 1; h["qk_only"] = False; h["warmup_steps"] = 0
        cav.append("dual_period/qk_only/warmup assumed at script defaults (1/False/0)")
        if rho is None: cav.append("rho not in name (e.g. '_v2'); unknown")
    if h["mode"] == "l2_finetune":
        h["lam"] = und(lam); h["qk_only"] = False
        if lam is None: cav.append("lam not parsed")

    if h["mode"] != "pretrain":
        h["pretrained_path"] = PRETRAIN_CKPT
        cav.append("pretrained_path inferred as pretrain/15000/params (standard for this study)")

    mx = max_ckpt_step(run)
    h["max_checkpoint_step"] = mx
    h["num_train_steps_configured"] = steps_k * 1000 if steps_k else None
    if steps_k is None:
        cav.append(f"num_train_steps not in name; max checkpoint step = {mx} (run may have been stopped early)")

    h["batch_size"] = 16
    h["config_name"] = "pi05_libero_taco"
    cav.append("batch_size/config_name assumed at study defaults (16 / pi05_libero_taco)")
    h["_caveats"] = cav
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for run in sorted(p for p in CKPT_BASE.iterdir() if p.is_dir()):
        out = run / "hparams.json"
        if out.exists():
            try:
                if not json.loads(out.read_text()).get("_backfilled"):
                    print(f"  SKIP {run.name} (authoritative hparams.json exists)"); continue
            except Exception:  # noqa: BLE001
                pass
        h = reconstruct(run.name, run)
        print(f"\n## {run.name}  -> mode={h.get('mode')}  caveats={len(h.get('_caveats', []))}")
        h["_saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        if args.dry_run:
            print(json.dumps(h, indent=2))
        else:
            out.write_text(json.dumps(h, indent=2))
            print(f"   wrote {out}")
    print("\nDONE" + (" (dry-run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
