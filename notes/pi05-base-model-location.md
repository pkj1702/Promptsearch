---
name: pi05-base-model-location
description: Where the downloaded pi0.5 base model lives (GCS source + local 12G caches)
metadata: 
  node_type: memory
  type: reference
  originSessionId: 9f2d5a50-de57-4c1f-a4c2-4507255687a3
---

The pi0.5 **base** model (generalist, pre-finetune; what `pi05_libero*` configs
warm-start from) comes from openpi's public **Google Cloud Storage** bucket, not
HuggingFace:
- Remote: `gs://openpi-assets/checkpoints/pi05_base/params`
- Local cache (12 GB): `/ephemeral/cache/openpi/openpi-assets/checkpoints/pi05_base/params`.
  The `~/.cache/openpi` copy was REMOVED 2026-06-11 to free root disk
  ([[project-data-paths-root-disk]]) — re-downloads on demand if needed.

Resolution: `CheckpointWeightLoader("gs://…")` → `openpi.shared.download.maybe_download`
maps the gs:// URI into `$OPENPI_DATA_HOME`. For this project always export
`OPENPI_DATA_HOME=/data/aayushi/openpi-cache` (downloads go to /data, not the full root).

HuggingFace is used only for the LIBERO *dataset* ([[libero40-dataset-layout]]).
The LIBERO-*finetuned* checkpoint (SOTA on LIBERO) is a different asset:
`gs://openpi-assets/checkpoints/pi05_libero` — it, not the base, is serve_policy's
default LIBERO checkpoint. See [[openpi-libero-eval-flow]].

Repo `./checkpoints` is a symlink → `/data/aayushi/checkpoints`. User's own trained
runs there: `pi05_libero/`, `pi05_libero_simul_admm_full/`, `pi05_libero_simul_admm_fullqkv/`.
