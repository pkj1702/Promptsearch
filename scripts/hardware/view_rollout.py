#!/usr/bin/env python3
"""Render a recorded hardware rollout's cameras side by side into an MP4.

A lightweight, dependency-free sanity check you can run on the robot PC right
after ``collect.sh`` records an episode -- before rsyncing to the GPU box and
running the full ``convert_hw_to_lerobot.py`` / ``inspect_dataset.py`` pipeline.

Usage:
    python view_rollout.py $ICON_RAW_ROOT/pretrain/push_bin_left/rollout_000
    python view_rollout.py rollout_000/rollout.npz --out /tmp/ep0.mp4
    python view_rollout.py rollout_000 --cameras camera_top --fps 20
"""

import argparse
import os
import sys
import zipfile

import cv2
import numpy as np


def _resize_to_height(frame: np.ndarray, h: int) -> np.ndarray:
    if frame.shape[0] == h:
        return frame
    w = int(round(frame.shape[1] * h / frame.shape[0]))
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


def resolve_npz_path(rollout: str) -> str:
    path = os.path.join(rollout, "rollout.npz") if os.path.isdir(rollout) else rollout
    if not os.path.isfile(path):
        sys.exit(f"no such file: {path}")
    return path


def default_out_path(npz_path: str) -> str:
    base = npz_path[: -len(".npz")] if npz_path.endswith(".npz") else npz_path
    return base + ".mp4"


def pick_cameras(npz, requested: str | None) -> list[str]:
    available = sorted(k for k in npz.files if k.startswith("camera_"))
    if not available:
        sys.exit("no camera_* arrays in this rollout")
    if requested is None:
        return available
    cams = [c.strip() for c in requested.split(",") if c.strip()]
    missing = [c for c in cams if c not in available]
    if missing:
        sys.exit(f"unknown camera(s) {missing}; available: {available}")
    return cams


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rollout", help="rollout_NNN/ directory, or its rollout.npz directly")
    p.add_argument("--out", default=None, help="output mp4 path (default: alongside the input)")
    p.add_argument("--cameras", default=None, help="comma-separated camera keys (default: all camera_* in the npz)")
    p.add_argument("--fps", type=float, default=None, help="output fps (default: the npz's own record_hz)")
    return p.parse_args()


def main():
    args = parse_args()
    npz_path = resolve_npz_path(args.rollout)
    out_path = args.out or default_out_path(npz_path)

    try:
        npz = np.load(npz_path)
    except zipfile.BadZipFile:
        sys.exit(
            f"{npz_path} is truncated -- the recorder was interrupted while writing it.\n"
            f"Compressing a full-res rollout takes ~15-20 s after the arm stops; a Ctrl-C "
            f"during that leaves a partial file.\n"
            f"Check meta.json for what the rollout was; the frames are not recoverable."
        )
    cameras = pick_cameras(npz, args.cameras)
    # np.load() on a compressed .npz lazily re-decompresses the whole array on
    # every npz[key] access -- load each camera stream into memory once here,
    # not per-frame inside the loop below.
    cam_arrays = {c: npz[c] for c in cameras}

    timestamps_ns = npz["timestamps_ns"]
    n = len(timestamps_ns)
    if n == 0:
        sys.exit("rollout has zero frames")

    fps = args.fps or float(npz["record_hz"])
    target_h = max(arr.shape[1] for arr in cam_arrays.values())
    total_w = sum(_resize_to_height(cam_arrays[c][0], target_h).shape[1] for c in cameras)

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (total_w, target_h))

    t0 = int(timestamps_ns[0])
    for i in range(n):
        tiles = [_resize_to_height(cam_arrays[c][i], target_h) for c in cameras]
        canvas = cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR)

        x = 0
        for cam, tile in zip(cameras, tiles):
            cv2.putText(canvas, cam, (x + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            x += tile.shape[1]

        elapsed = (int(timestamps_ns[i]) - t0) / 1e9
        cv2.putText(
            canvas,
            f"t={elapsed:6.2f}s  frame {i + 1}/{n}",
            (12, target_h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(canvas)

    writer.release()
    print(f"wrote {out_path} ({total_w}x{target_h}, {n} frames, {fps:.1f} fps)")


if __name__ == "__main__":
    main()
