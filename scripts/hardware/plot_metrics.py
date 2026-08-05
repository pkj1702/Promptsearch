#!/usr/bin/env python3
"""Plot training curves from a run's train_metrics.jsonl.

Generic: it plots every numeric metric present, so it works for both the plain
finetune runs (loss, grad_norm, param_norm) and the weighted-TACO runs (task_loss,
total_loss, grad_norm, drift, dual_norm, rho_scale). Loss-like metrics get a log
y-axis and an EMA overlay; the rest are plotted raw. If both total_loss and
task_loss are present, a derived "penalty = total - task" panel is added.

Usage:
    # point at the jsonl, or at the run dir that contains it
    uv run scripts/hardware/plot_metrics.py checkpoints/pi05_icon_arm_taco/<exp>
    uv run scripts/hardware/plot_metrics.py .../train_metrics.jsonl --out /tmp/curves.png

By default the PNG is written next to the jsonl as train_curves.png.
"""

import dataclasses
import json
import math
import pathlib

import matplotlib as mpl

mpl.use("Agg")  # headless; works over SSH
import matplotlib.pyplot as plt
import numpy as np
import tyro

# Substrings that mark a metric as loss-like (log scale + EMA).
LOG_KEYS = ("loss",)


@dataclasses.dataclass
class Args:
    path: tyro.conf.Positional[pathlib.Path]
    """train_metrics.jsonl, or a run dir containing it."""
    out: pathlib.Path | None = None
    """Output PNG (default: train_curves.png next to the jsonl)."""
    ema: float = 0.15
    """EMA smoothing factor for loss curves (0 = none, higher = smoother recent)."""
    dpi: int = 110


def ema(x: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return x
    y = x.astype(float).copy()
    for i in range(1, len(y)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
    return y


def main(args: Args) -> None:
    jsonl = args.path / "train_metrics.jsonl" if args.path.is_dir() else args.path
    if not jsonl.is_file():
        raise SystemExit(f"no train_metrics.jsonl at {jsonl}")

    rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{jsonl} is empty")
    step = np.array([r.get("step", i) for i, r in enumerate(rows)])

    # Every numeric key except step, in first-seen order.
    keys = [k for k in rows[0] if k != "step" and isinstance(rows[0][k], int | float)]

    def col(k):
        return np.array([r.get(k, np.nan) for r in rows], dtype=float)

    # Derived penalty panel when both losses are present.
    panels = list(keys)
    have_penalty = "total_loss" in keys and "task_loss" in keys
    if have_penalty:
        panels.append("penalty (total-task)")

    n = len(panels)
    ncol = min(3, n)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.3 * ncol, 4.0 * nrow), squeeze=False)
    axes = axes.ravel()

    for ax, key in zip(axes, panels, strict=False):
        if key == "penalty (total-task)":
            y = col("total_loss") - col("task_loss")
            ax.plot(step, y, color="#d95f0e", lw=1.2)
            ax.set_title("penalty  (total - task)")
        else:
            y = col(key)
            is_log = any(s in key for s in LOG_KEYS) and np.nanmin(y) > 0
            ax.plot(step, y, color="#9ecae1", lw=1, label="raw" if is_log else None)
            if is_log:
                ax.plot(step, ema(y, args.ema), color="#08519c", lw=2, label="EMA")
                ax.set_yscale("log")
                ax.legend(fontsize=8)
            ax.set_title(key)
        ax.grid(alpha=0.3)
        ax.set_xlabel("step")

    for ax in axes[n:]:  # hide unused panels
        ax.set_visible(False)

    fig.suptitle(jsonl.parent.name, fontsize=12)
    fig.tight_layout()
    out = args.out or jsonl.with_name("train_curves.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"saved: {out}")

    # Console summary.
    print(f"{len(rows)} log points, steps {int(step[0])}..{int(step[-1])}")
    for k in keys:
        y = col(k)
        extra = f", min {np.nanmin(y):.4g} @ {int(step[np.nanargmin(y)])}" if "loss" in k else ""
        print(f"  {k:<12} {y[0]:.4g} -> {y[-1]:.4g}{extra}")


if __name__ == "__main__":
    main(tyro.cli(Args))
