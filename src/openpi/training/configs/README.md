# Train configs

Each YAML file in this directory defines one `TrainConfig` (see `openpi/training/config.py`). All
files are loaded at import time; the config name defaults to the file name without the extension.
Extra config directories can be added via the `OPENPI_CONFIG_DIR` environment variable
(colon-separated); configs found there are loaded on top and can override built-in configs by name.

## Schema

```yaml
name: my_config                # optional, defaults to the file name
base: pi05_libero              # optional, inherit all fields from another YAML config
freeze_filter_from_model: true # optional, sets freeze_filter to model.get_freeze_filter()
<field>: <value>               # any other TrainConfig field, e.g. batch_size, num_train_steps, ...
```

Values are converted to Python objects as follows:

- A mapping with a `_target_` key is instantiated by importing the dotted path and calling it with
  the remaining keys as keyword arguments:

  ```yaml
  model:
    _target_: openpi.models.pi0_config.Pi0Config
    pi05: true
    action_horizon: 10
  ```

- A mapping with a single `_ref_` key resolves the dotted path *without* calling it — useful for
  enum members and other module attributes:

  ```yaml
  action_space:
    _ref_: openpi.training.droid_rlds_dataset.DroidActionSpace.JOINT_POSITION
  ```

- Lists become tuples; everything else is used as-is.

## Notes

- `base` replaces whole fields — there is no deep merging. To change e.g. `model.action_horizon`,
  redefine the full `model` mapping.
- YAML 1.1 parses `5e-5` (without a decimal point) as a *string*; always write floats like `5.0e-5`.
- Freeze filters are nnx filter objects and cannot be written in YAML; use
  `freeze_filter_from_model: true` for LoRA finetuning configs.
- Data transforms that need custom logic live in Python (e.g.
  `openpi.training.config.DroidTransformFactory`, `LeRobotLiberoDataConfig`); YAML configs
  reference them via `_target_`. For a new dataset, add a `DataConfigFactory` subclass in
  `config.py` and point your YAML's `data._target_` at it.

## Example: fine-tuning variant via inheritance

```yaml
# my_experiment.yaml
base: pi05_libero_t2zw_green_mug_delock
exp_name: my_experiment
batch_size: 16
visual_drift_reg: 5.0e-4
```

Then run: `uv run scripts/train.py my_experiment`
