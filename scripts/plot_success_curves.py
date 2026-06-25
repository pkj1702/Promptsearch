"""Plot success-rate curves over training steps for ADMM banks.

Reads data/libero/admm_<bank>_step<step>/<suite>/results_<suite>.json (produced
by examples/libero/main.py + the patched results writer) and plots success rate
vs training step, one line per (bank, suite).

Usage:
    python scripts/plot_success_curves.py --root data/libero --out success_curves.png
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
from collections import defaultdict

import matplotlib.pyplot as plt


ADMM_RE = re.compile(r"admm_(?P<bank>[AB])_step(?P<step>\d+)")
LORA_RE = re.compile(r"lora_step(?P<step>\d+)")
BASELINE_RE = re.compile(r"baseline_step(?P<step>\d+)")


def collect(root: pathlib.Path) -> dict[tuple[str, str], list[tuple[int, float]]]:
    """Returns {(label, suite): [(step, success_rate), ...]} sorted by step.
    Labels: 'A', 'B' for ADMM banks; 'LoRA' for the standalone fine-tune;
    'Baseline' for the full pi0.5 finetune (no consensus)."""
    out: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for d in root.iterdir():
        if not d.is_dir():
            continue
        if (m := ADMM_RE.match(d.name)):
            label, step = m["bank"], int(m["step"])
        elif (m := LORA_RE.match(d.name)):
            label, step = "LoRA", int(m["step"])
        elif (m := BASELINE_RE.match(d.name)):
            label, step = "Baseline", int(m["step"])
        else:
            continue
        for suite_dir in d.iterdir():
            if not suite_dir.is_dir():
                continue
            for js in suite_dir.glob("results_*.json"):
                r = json.loads(js.read_text())
                out[(label, r["task_suite"])].append((step, r["total_success_rate"]))
    for k in out:
        out[k].sort(key=lambda x: x[0])
    return out


SERIES_STYLE = {
    "A":        ("tab:blue",   "Bank A (consensus)"),
    "B":        ("tab:orange", "Bank B (consensus)"),
    "LoRA":     ("tab:green",  "LoRA (single-task FT)"),
    "Baseline": ("tab:red",    "Baseline (full pi0.5, no consensus)"),
}


def plot(curves, out_path: pathlib.Path) -> None:
    suites = sorted({suite for _, suite in curves})
    fig, axes = plt.subplots(1, len(suites), figsize=(4 * len(suites), 4), sharey=True)
    if len(suites) == 1:
        axes = [axes]
    for ax, suite in zip(axes, suites):
        for label, (color, legend) in SERIES_STYLE.items():
            data = curves.get((label, suite))
            if not data:
                continue
            steps, rates = zip(*data)
            ax.plot(steps, [r * 100 for r in rates], "-o", color=color, label=legend)
        ax.set_title(suite)
        ax.set_xlabel("training step")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("success rate (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("data/libero"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("success_curves.png"))
    args = ap.parse_args()

    curves = collect(args.root)
    if not curves:
        raise SystemExit(f"No admm_<bank>_step<N>/*/results_*.json found under {args.root}")
    print(f"Found {len(curves)} (bank, suite) curves: {sorted(curves)}")
    plot(curves, args.out)


if __name__ == "__main__":
    main()
