r"""L2 (and relative / cosine) drift between the parameters of two openpi checkpoints.

Loads two param pytrees (e.g. a pretrained θ_pre and a finetuned θ, or ANY two
checkpoints), aligns them by path, and reports how far they have drifted:

  * GLOBAL   — ‖θ_A − θ_B‖₂ over all shared params, relative ‖Δ‖/‖θ_B‖, cosine sim.
  * PER-GROUP — the same, bucketed by the parameter groups TACO uses (qkv, attn, mlp,
                vision, language, action_expert, action_proj, norm, ...). Groups overlap
                (attn ⊂ llm) — each is reported independently.
  * TOP-K    — the individual tensors with the largest absolute (and relative) drift.

Metrics per bucket:
  L2   = sqrt(Σ (a−b)²)
  rel  = ‖a−b‖ / ‖b‖         (drift as a fraction of the *B* / reference magnitude)
  cos  = Σ a·b / (‖a‖·‖b‖)   (1.0 = identical direction)

The path argument can be either a checkpoint dir (…/<step>, a `params/` subdir is used
automatically), a `…/params` dir, or a gs:// path (auto-downloaded).

Usage:
    # pretrained vs finetuned (the common case)
    uv run scripts/param_l2_diff.py \
        /data/aayushi/checkpoints/pi05_libero_taco/pi05_bc_pretrain_32of40_seed7_lr1e-5/15000 \
        /data/aayushi/checkpoints/pi05_libero_taco/pi05_taco_action_full_task3_seed7_lr1e-5_rho0_02_dp20_cp10/9999

    # any two, more layers, dump JSON
    uv run scripts/param_l2_diff.py A B --top-k 30 --json /tmp/drift.json

    # restrict the per-group table to a few groups
    uv run scripts/param_l2_diff.py A B --groups qkv attn mlp vision language
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

import flax.traverse_util as traverse_util
import numpy as np

import openpi.models.model as _model
import openpi.shared.download as download


# Group -> predicate on the flattened param path (sep="/"), mirroring _group_filter in
# scripts/train_pi05_taco.py. In the pi0.5 tree: img = SigLIP vision; llm = dual-expert
# Gemma where *_1 = the action expert; action_* / *time_mlp = the flow-matching head.
def _group_predicates() -> dict[str, "callable[[str], bool]"]:
    def has(*subs):  # key contains any of the substrings
        return lambda k: any(s in k for s in subs)

    is_action_expert = lambda k: ("llm" in k) and ("_1" in k)  # noqa: E731
    is_action_proj = has("action_in_proj", "action_out_proj", "time_mlp", "state_proj", "action_time_mlp")
    is_qkv = lambda k: re.search(r"qkv_einsum|q_einsum|kv_einsum", k) is not None  # noqa: E731
    return {
        "all": lambda k: True,
        "vision": has("img"),
        "language": lambda k: ("llm" in k) and not is_action_expert(k),
        "action_expert": is_action_expert,
        "action_proj": is_action_proj,
        "action_full": lambda k: is_action_expert(k) or is_action_proj(k),
        "llm_full": has("llm"),
        "attn": lambda k: ("llm" in k) and ("attn" in k),
        "mlp": lambda k: ("llm" in k) and ("mlp" in k),
        "qkv": is_qkv,
        "norm": has("norm"),
    }


def _resolve_params_dir(path: str) -> str:
    """Accept a checkpoint dir, a …/params dir, or a gs:// path; return the params path."""
    if str(path).startswith("gs://"):
        local = download.maybe_download(str(path))
        return str(local)
    p = pathlib.Path(path).expanduser().resolve()
    if (p / "params").is_dir():
        return str(p / "params")
    return str(p)


def _load_flat(path: str) -> dict[str, np.ndarray]:
    params_dir = _resolve_params_dir(path)
    params = _model.restore_params(params_dir, restore_type=np.ndarray)
    flat = traverse_util.flatten_dict(params, sep="/")
    # drop any non-array leaves (e.g. ShapeDtypeStruct placeholders); cast to f64 for accuracy.
    return {k: np.asarray(v, dtype=np.float64) for k, v in flat.items() if hasattr(v, "shape")}


class _Acc:
    """Running accumulators for one bucket: enough to recover L2, relative, and cosine."""

    __slots__ = ("diff2", "a2", "b2", "dot", "n_tensors", "n_params")

    def __init__(self):
        self.diff2 = self.a2 = self.b2 = self.dot = 0.0
        self.n_tensors = 0
        self.n_params = 0

    def add(self, diff2, a2, b2, dot, n_params):
        self.diff2 += diff2
        self.a2 += a2
        self.b2 += b2
        self.dot += dot
        self.n_tensors += 1
        self.n_params += n_params

    def metrics(self) -> dict:
        l2 = float(np.sqrt(self.diff2))
        bnorm = float(np.sqrt(self.b2))
        anorm = float(np.sqrt(self.a2))
        rel = l2 / bnorm if bnorm > 0 else float("nan")
        cos = self.dot / (anorm * bnorm) if anorm > 0 and bnorm > 0 else float("nan")
        return {"l2": l2, "rel": rel, "cos": cos, "n_tensors": self.n_tensors, "n_params": self.n_params}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt_a", help="First checkpoint (A). Often the finetuned model θ.")
    ap.add_argument("ckpt_b", help="Second checkpoint (B) — the reference for relative drift. Often θ_pre.")
    ap.add_argument("--top-k", type=int, default=20, help="How many most-drifted tensors to list (default 20).")
    ap.add_argument("--groups", nargs="*", default=None,
                    help="Subset of groups to report (default: all groups). See --list-groups.")
    ap.add_argument("--json", dest="json_out", default=None, help="Also write full results to this JSON path.")
    args = ap.parse_args()

    print(f"A (θ)     = {args.ckpt_a}")
    print(f"B (θ_ref) = {args.ckpt_b}\nloading …")
    flat_a = _load_flat(args.ckpt_a)
    flat_b = _load_flat(args.ckpt_b)

    keys_a, keys_b = set(flat_a), set(flat_b)
    shared = sorted(keys_a & keys_b)
    only_a, only_b = sorted(keys_a - keys_b), sorted(keys_b - keys_a)
    if only_a or only_b:
        print(f"WARNING: {len(only_a)} tensors only in A, {len(only_b)} only in B — compared on "
              f"{len(shared)} shared tensors.")
        for k in (only_a[:3] + only_b[:3]):
            print(f"   unmatched: {k}")
    if not shared:
        raise SystemExit("No shared parameter tensors between the two checkpoints — nothing to compare.")

    preds = _group_predicates()
    groups = args.groups or list(preds)
    bad = [g for g in groups if g not in preds]
    if bad:
        raise SystemExit(f"unknown group(s) {bad}; choose from {sorted(preds)}")

    glob = _Acc()
    accs = {g: _Acc() for g in groups}
    per_tensor = []  # (key, l2, rel, cos, n_params)

    for k in shared:
        a, b = flat_a[k], flat_b[k]
        if a.shape != b.shape:
            print(f"WARNING: shape mismatch at {k}: {a.shape} vs {b.shape} — skipped.")
            continue
        d = a - b
        diff2 = float(np.sum(d * d))
        a2 = float(np.sum(a * a))
        b2 = float(np.sum(b * b))
        dot = float(np.sum(a * b))
        n = a.size

        glob.add(diff2, a2, b2, dot, n)
        for g in groups:
            if preds[g](k):
                accs[g].add(diff2, a2, b2, dot, n)

        l2 = np.sqrt(diff2)
        bnorm = np.sqrt(b2)
        anorm = np.sqrt(a2)
        per_tensor.append((
            k, l2,
            (l2 / bnorm) if bnorm > 0 else float("nan"),
            (dot / (anorm * bnorm)) if anorm > 0 and bnorm > 0 else float("nan"),
            n,
        ))

    gm = glob.metrics()
    print("\n================  GLOBAL drift (A vs B)  ================")
    print(f"  ‖A−B‖₂ = {gm['l2']:.6g}   relative ‖A−B‖/‖B‖ = {gm['rel']:.4%}   cosine = {gm['cos']:.6f}")
    print(f"  over {gm['n_tensors']} tensors / {gm['n_params']/1e6:.1f}M params")

    print("\n================  PER-GROUP drift  ================")
    print(f"  {'group':<15}{'params(M)':>11}{'L2':>14}{'rel':>10}{'cosine':>11}")
    print("  " + "-" * 60)
    # sort groups by descending relative drift for readability (but keep 'all' first)
    ordered = ["all"] + sorted((g for g in groups if g != "all"),
                               key=lambda g: -(accs[g].metrics()["rel"] if accs[g].n_tensors else -1))
    for g in ordered:
        if g not in accs:
            continue
        m = accs[g].metrics()
        if m["n_tensors"] == 0:
            print(f"  {g:<15}{'(no matching tensors)':>46}")
            continue
        print(f"  {g:<15}{m['n_params']/1e6:>11.1f}{m['l2']:>14.6g}{m['rel']:>10.2%}{m['cos']:>11.5f}")

    print(f"\n================  TOP-{args.top_k} most-drifted tensors (by L2)  ================")
    print(f"  {'L2':>12}{'rel':>10}{'cosine':>10}{'params(M)':>11}  tensor")
    for k, l2, rel, cos, n in sorted(per_tensor, key=lambda t: -t[1])[:args.top_k]:
        print(f"  {l2:>12.6g}{rel:>10.2%}{cos:>10.4f}{n/1e6:>11.3f}  {k}")

    print(f"\n================  TOP-{args.top_k} most-drifted tensors (by relative)  ================")
    print(f"  {'rel':>10}{'L2':>12}{'cosine':>10}{'params(M)':>11}  tensor")
    for k, l2, rel, cos, n in sorted(per_tensor, key=lambda t: -(t[2] if t[2] == t[2] else -1))[:args.top_k]:
        print(f"  {rel:>10.2%}{l2:>12.6g}{cos:>10.4f}{n/1e6:>11.3f}  {k}")

    if args.json_out:
        out = {
            "ckpt_a": args.ckpt_a,
            "ckpt_b": args.ckpt_b,
            "global": gm,
            "per_group": {g: accs[g].metrics() for g in groups},
            "unmatched_a": only_a,
            "unmatched_b": only_b,
            "per_tensor": [
                {"key": k, "l2": l2, "rel": rel, "cos": cos, "n_params": n}
                for (k, l2, rel, cos, n) in sorted(per_tensor, key=lambda t: -t[1])
            ],
        }
        pathlib.Path(args.json_out).write_text(json.dumps(out, indent=2))
        print(f"\nWrote full results -> {args.json_out}")


if __name__ == "__main__":
    main()
