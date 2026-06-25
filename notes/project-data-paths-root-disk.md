---
name: project-data-paths-root-disk
description: "Root / is chronically full on this box — put ALL training/eval I/O on /data; the env vars and paths to use"
metadata:
  node_type: memory
  type: project
  originSessionId: 9f2d5a50-de57-4c1f-a4c2-4507255687a3
---

This box (`brev-z65a5kwue`) has root `/` (`/dev/sda1`, 193G) **chronically ~100% full** —
and `/home`, `/ephemeral`, `/tmp` all live on it. The scratch volume is `/data`
(`/dev/md127`, 19T, ~16T free). When `/` fills, the Claude harness can't write command
output to `/tmp` and Bash calls return "exit 1, no output" — workaround: redirect command
output to a `/data` file and Read it back.

**Always route training/eval I/O to /data** via these env vars (set before launching):
- `OPENPI_DATA_HOME=/data/aayushi/openpi-cache` (model downloads, e.g. pi05_libero 12G land here)
- `TMPDIR=/data/aayushi/tmp`
- `JAX_COMPILATION_CACHE_DIR=/data/aayushi/jax-cache`

Key locations:
- Checkpoints: `./checkpoints` → symlink → `/data/aayushi/checkpoints/<config>/<exp>/<step>/`
- Eval outputs: `/data/aayushi/libero_eval/<label>/<suite>/results_<suite>.json` (+ videos, summary.json)
- Train logs: `/data/aayushi/train_logs/`
- LeRobot dataset (physical-intelligence/libero): `/data/aayushi/hf-cache` (HF cache)

**Shared machine** — other users (ethan, kyungjoon, adam) have homes on `/`. User said:
do NOT delete others' work; ASK before removing anything. Safe cleanup done this session
(with permission): removed redundant `~/.cache/openpi` (12G dup of the /ephemeral copy;
[[pi05-base-model-location]]). Bigger levers if needed (ask first): `/ephemeral/cache/uv`
(~40G shared uv cache), `~/.cache/jax`.

Harness gotchas seen here: foreground `sleep` is blocked (use background); the login
shell has `set -e`, so a bare `pkill`/`pgrep` returning non-zero aborts the whole Bash
call — guard with `|| true` or `set +e`.
