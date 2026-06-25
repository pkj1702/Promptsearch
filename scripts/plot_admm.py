"""Plot ADMM training curves for a simultaneous-ADMM run.

Reads metrics from one of:
  --jsonl <path>   the per-log-interval JSONL written by train_simultaneous_admm_fullqkv.py
  --run <path>     a W&B run (entity/project/run_id)
  --local <dir>    a local W&B run dir

Renders four subplots:
  1. task_loss_A vs task_loss_B (with admm_start_loss reference line)
  2. residual_A vs residual_B  (=‖θ − z‖)
  3. dual_norm_A vs dual_norm_B
  4. rho_scale activation gate

Usage:
    python scripts/plot_admm.py --jsonl <ckpt_base>/<exp_name>_metrics.jsonl --out admm_curves.png
    python scripts/plot_admm.py --run <entity>/openpi/<run_id> --out admm_curves.png
    python scripts/plot_admm.py --local wandb/run-<timestamp>-<id>/ --out admm_curves.png
"""

from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib.pyplot as plt
import pandas as pd


METRICS = [
    ("task_loss_A", "task_loss_B"),
    ("residual_A", "residual_B"),
    ("rho_scale",),
]


def load_from_wandb_api(run_path: str) -> pd.DataFrame:
    import wandb
    api = wandb.Api()
    run = api.run(run_path)
    keys = [m for tup in METRICS for m in tup] + ["loss_ema_A", "loss_ema_B"]
    return run.history(keys=keys, pandas=True).sort_values("_step")


def load_from_local(run_dir: pathlib.Path) -> pd.DataFrame:
    """Parse a local wandb run directory by reading the per-step events log."""
    # wandb stores per-step records in files/wandb-history.jsonl
    hist_file = run_dir / "files" / "wandb-history.jsonl"
    if not hist_file.exists():
        raise FileNotFoundError(f"No history file at {hist_file}; pass --run instead")
    rows = [json.loads(l) for l in hist_file.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows).sort_values("_step")
    return df.rename(columns={"_step": "step"})


def load_from_jsonl(path: pathlib.Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows).sort_values("step")


def plot(df: pd.DataFrame, out: pathlib.Path, admm_start_loss: float = 0.15) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    step = df["step"]

    axes[0].plot(step, df["task_loss_A"], label="A (spatial)", color="tab:blue")
    axes[0].plot(step, df["task_loss_B"], label="B (object)", color="tab:orange")
    axes[0].axhline(admm_start_loss, color="gray", linestyle="--", linewidth=0.7, label=f"admm_start={admm_start_loss}")
    axes[0].set_ylabel("task loss")
    axes[0].set_yscale("log")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(step, df["residual_A"], label="‖θ_A − z‖", color="tab:blue")
    axes[1].plot(step, df["residual_B"], label="‖θ_B − z‖", color="tab:orange")
    axes[1].set_ylabel("ADMM residual")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    axes[2].plot(step, df["dual_norm_A"], label="‖u_A‖", color="tab:blue")
    axes[2].plot(step, df["dual_norm_B"], label="‖u_B‖", color="tab:orange")
    axes[2].set_ylabel("dual norm")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    axes[3].plot(step, df["rho_scale"], color="tab:green")
    axes[3].set_ylabel("ρ_scale (gate)")
    axes[3].set_xlabel("training step")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"Wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=pathlib.Path, help="metrics JSONL written by training script")
    ap.add_argument("--run", help="wandb run path (entity/project/run_id)")
    ap.add_argument("--local", type=pathlib.Path, help="local wandb run dir")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("admm_curves.png"))
    ap.add_argument("--admm-start-loss", type=float, default=0.15)
    args = ap.parse_args()

    if args.jsonl:
        df = load_from_jsonl(args.jsonl)
    elif args.local:
        df = load_from_local(args.local)
    elif args.run:
        df = load_from_wandb_api(args.run)
    else:
        raise SystemExit("Pass --jsonl <path>, --run <wandb path>, or --local <dir>")

    plot(df, args.out, args.admm_start_loss)


if __name__ == "__main__":
    main()
