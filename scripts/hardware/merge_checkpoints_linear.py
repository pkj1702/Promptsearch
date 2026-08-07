"""Linear weight-space interpolation ("model soup" / WiSE-FT) of two ICON xArm pi0.5
param checkpoints.

    theta_merged = alpha * theta_sft + (1 - alpha) * theta_pretrained   (leaf-wise)

Use it to trade off NEW-task performance against OLD-task retention with a single knob:
alpha=1 is the finetune, alpha=0 is the pretrain, and points in between often keep most of
the new task while recovering the old ones -- the linear-interpolation baseline that
weighted-TACO (train_hardware_taco.py) is measured against.

Writes a servable checkpoint dir: <out>/params (orbax PyTree, same on-disk format as
save_state's `params` item, so serve_hardware_single.py / model.restore_params load it
directly) plus <out>/assets/ (norm stats copied from --assets-from, default the PRETRAINED
checkpoint). Runs on CPU (params restored as numpy) -- no GPU needed.

The two inputs MUST share identical param structure AND identical norm stats -- true for a
finetune and the pretrain it was initialized from (and for a TACO finetune, which reuses
theta_pre's stats). A merge across different normalized action spaces is meaningless, so
mismatched norm stats abort by default (override with --allow-normstats-mismatch).

Usage:
    uv run scripts/hardware/merge_checkpoints_linear.py \
        --sft        checkpoints/pi05_icon_arm_taco/icon_wtaco_cake/9999 \
        --pretrained checkpoints/pi05_icon_arm_multi/icon_pretrain_5task/19999 \
        --alpha 0.5 \
        --out        checkpoints/pi05_icon_arm_soup/icon_soup_cake_a0.5

Then serve it with:
    uv run scripts/hardware/serve_hardware_single.py --checkpoint <out> --asset-id aayushis196/icon_arm
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import flax.traverse_util as traverse_util
import numpy as np
import orbax.checkpoint as ocp

import openpi.models.model as _model


def _norm_stats_files(ckpt_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    """Map asset_id -> norm_stats.json path under <ckpt>/assets/<asset_id>/."""
    assets = ckpt_dir / "assets"
    return {p.parent.name: p for p in assets.glob("*/norm_stats.json")} if assets.is_dir() else {}


def _check_norm_stats_match(sft_dir: pathlib.Path, pre_dir: pathlib.Path, *, allow_mismatch: bool) -> None:
    """A soup is only valid if both models normalize actions/state identically."""
    sft_ns, pre_ns = _norm_stats_files(sft_dir), _norm_stats_files(pre_dir)
    common = set(sft_ns) & set(pre_ns)
    if not common:
        print(
            f"[merge] WARNING: no shared norm_stats to compare ({sorted(sft_ns)} vs {sorted(pre_ns)}); skipping check"
        )
        return
    for asset_id in sorted(common):
        a = json.loads(sft_ns[asset_id].read_text())
        b = json.loads(pre_ns[asset_id].read_text())
        if a == b:
            print(f"[merge] norm stats match for asset_id '{asset_id}'")
            continue
        msg = (
            f"norm stats DIFFER for asset_id '{asset_id}' between --sft and --pretrained. A weight-space "
            f"soup across different normalized action spaces is meaningless."
        )
        if allow_mismatch:
            print(f"[merge] WARNING: {msg} (continuing due to --allow-normstats-mismatch)")
        else:
            raise SystemExit(f"[merge] ABORT: {msg} Pass --allow-normstats-mismatch to override.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft", required=True, help="SFT/finetune checkpoint step dir (containing params/).")
    ap.add_argument("--pretrained", required=True, help="Pretrained checkpoint step dir (containing params/).")
    ap.add_argument("--out", required=True, help="Output checkpoint dir to create (must not exist).")
    ap.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Weight on SFT: merged = alpha*sft + (1-alpha)*pretrained. Default 0.5.",
    )
    ap.add_argument(
        "--assets-from",
        default=None,
        help="Dir whose assets/ (norm stats) to copy into <out>. Default: --pretrained "
        "(the merged model lives in the pretrain's normalized action space).",
    )
    ap.add_argument(
        "--allow-normstats-mismatch",
        action="store_true",
        help="Proceed even if the two checkpoints' norm stats differ (normally an abort).",
    )
    args = ap.parse_args()

    sft_dir = pathlib.Path(args.sft)
    pre_dir = pathlib.Path(args.pretrained)
    out_dir = pathlib.Path(args.out)
    alpha = args.alpha
    if not (0.0 <= alpha <= 1.0):
        raise SystemExit(f"--alpha must be in [0,1], got {alpha}")
    if out_dir.exists():
        raise SystemExit(f"--out already exists, refusing to overwrite: {out_dir}")

    _check_norm_stats_match(sft_dir, pre_dir, allow_mismatch=args.allow_normstats_mismatch)

    print(f"[merge] SFT        = {sft_dir / 'params'}")
    sft = _model.restore_params(sft_dir / "params", restore_type=np.ndarray)
    print(f"[merge] pretrained = {pre_dir / 'params'}")
    pre = _model.restore_params(pre_dir / "params", restore_type=np.ndarray)

    fs = traverse_util.flatten_dict(sft)
    fp = traverse_util.flatten_dict(pre)
    if set(fs) != set(fp):
        only_s = sorted(set(fs) - set(fp))[:3]
        only_p = sorted(set(fp) - set(fs))[:3]
        raise SystemExit(f"param key mismatch -- only in sft: {only_s}; only in pretrained: {only_p}")

    merged_flat = {}
    for k in fs:
        a, b = fs[k], fp[k]
        if a.shape != b.shape:
            raise SystemExit(f"shape mismatch at {'/'.join(k)}: {a.shape} vs {b.shape}")
        # interpolate in float64 for precision, cast back to the stored dtype.
        merged_flat[k] = (alpha * a.astype(np.float64) + (1.0 - alpha) * b.astype(np.float64)).astype(a.dtype)
    merged = traverse_util.unflatten_dict(merged_flat)
    print(
        f"[merge] interpolated {len(merged_flat)} arrays at alpha={alpha} (merged = {alpha}*sft + {1 - alpha}*pretrained)"
    )

    out_dir.mkdir(parents=True, exist_ok=False)
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save((out_dir / "params").resolve(), ocp.args.PyTreeSave({"params": merged}))
    print(f"[merge] saved params -> {out_dir / 'params'}")

    assets_src = pathlib.Path(args.assets_from) if args.assets_from else pre_dir
    if (assets_src / "assets").exists():
        shutil.copytree(assets_src / "assets", out_dir / "assets")
        print(f"[merge] copied assets <- {assets_src / 'assets'}")
    else:
        print(f"[merge] WARNING: no assets/ at {assets_src}; serving will rely on config norm stats")

    # sanity: reload the merged checkpoint exactly as serve would.
    rt = traverse_util.flatten_dict(_model.restore_params(out_dir / "params", restore_type=np.ndarray))
    assert set(rt) == set(merged_flat), "reloaded merged params structure differs!"
    print(f"[merge] reload OK: {len(rt)} arrays. Serve with: serve_hardware_single.py --checkpoint {out_dir}")


if __name__ == "__main__":
    main()
