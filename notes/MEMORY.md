# Memory Index

- [pi05 TACO continual-learning](pi05-taco-continual-learning.md) — the project: pretrain→finetune pi0.5 on LIBERO with one-sided QKV drift penalty; config + scripts/train_pi05_taco.py; phase status
- [pi05 LIBERO eval results](pi05-libero-eval-results.md) — LIBERO-40 numbers: pi05_libero 96.9%, base 0%, TACO-holdout8 91.9% holdout / 64.4% pretrain
- [project data paths & root disk](project-data-paths-root-disk.md) — root / is full; put all I/O on /data; OPENPI_DATA_HOME/TMPDIR/JAX cache env vars; shared box, ask before deleting
- [LIBERO-40 dataset layout](libero40-dataset-layout.md) — physical-intelligence/libero is 40 tasks; suite ranges; filter by task STRING not index
- [TACO = one-sided ADMM](taco-is-one-sided-admm.md) — reuses src/openpi/training/admm.py with full_qkv=True and z frozen to θ_pre
- [pi0.5 base model location](pi05-base-model-location.md) — gs://openpi-assets/checkpoints/pi05_base/params; cached 12G at /ephemeral/cache (~/.cache/openpi copy was removed)
- [openpi LIBERO eval flow](openpi-libero-eval-flow.md) — serve_policy.py + examples/libero/main.py; use scripts/eval_pi05_libero40.sh + libero_task_split.py + eval_summary_pi05_holdout.py
