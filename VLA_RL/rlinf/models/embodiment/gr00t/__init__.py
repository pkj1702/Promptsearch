# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from omegaconf import DictConfig


def get_model(cfg: DictConfig, torch_dtype=torch.bfloat16):
    from pathlib import Path

    from rlinf.utils.patcher import Patcher

    Patcher.clear()
    Patcher.add_patch(
        "gr00t.data.embodiment_tags.EmbodimentTag",
        "rlinf.models.embodiment.gr00t.embodiment_tags.EmbodimentTag",
    )
    Patcher.add_patch(
        "gr00t.data.embodiment_tags.EMBODIMENT_TAG_MAPPING",
        "rlinf.models.embodiment.gr00t.embodiment_tags.EMBODIMENT_TAG_MAPPING",
    )
    Patcher.apply()

    from gr00t.experiment.data_config import load_data_config

    from rlinf.models.embodiment.gr00t.gr00t_action_model import (
        GR00T_N1_5_ForRLActionPrediction,
        GR00TCPGConfig,
    )
    from rlinf.models.embodiment.gr00t.utils import replace_dropout_with_identity

    # "new_embodiment" = gr00t's reserved tag for fine-tuned checkpoints (DeLock LIBERO ckpts);
    # same LIBERO Franka modality config (video.image + video.wrist_image, 8-dim state/7-dim action,
    # min_max norm — identical to Isaac-GR00T-n1.5 examples/Libero/custom_data_config:LiberoDataConfig).
    if cfg.embodiment_tag in ("libero_franka", "isaaclab_franka", "new_embodiment"):
        data_config = load_data_config(
            cfg.get(
                "data_config",
                "rlinf.models.embodiment.gr00t.modality_config:LiberoFrankaDataConfig",
            )
        )
    elif cfg.embodiment_tag == "maniskill_widowx":
        data_config = load_data_config(
            "rlinf.models.embodiment.gr00t.modality_config:ManiskillWidowXDataConfig"
        )
    else:
        raise ValueError(f"Invalid embodiment tag: {cfg.embodiment_tag}")
    modality_config = data_config.modality_config()
    modality_transform = data_config.transform()

    # The transformer rigisteration is done in gr00t/model/gr00t_n1.py
    model_path = Path(cfg.model_path)
    if not model_path.exists():
        # raise error or it triggers auto download from hf(It's cool but we don't have internet connection.)
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    # DeLock CPG (kept ON during RL) + optional positive-prompt override; see gr00t_action_model.py.
    cpg_cfg = GR00TCPGConfig(
        enable=bool(cfg.get("cpg_enable", False)),
        negative_prompt=str(cfg.get("cpg_negative_prompt", "")),
        guidance_scale=float(cfg.get("cpg_guidance_scale", 1.0)),
        eval_guidance_scale=cfg.get("cpg_eval_guidance_scale", None),
        guidance_clip=cfg.get("cpg_guidance_clip", None),
        neg_grad=str(cfg.get("cpg_neg_grad", "full")),
        prompt_override=cfg.get("prompt_override", None),
        language_nested=bool(cfg.get("language_nested", True)),
        pde_canonical_prompt=cfg.get("pde_canonical_prompt", None),
        pde_mixed_backprop=bool(cfg.get("pde_mixed_backprop", False)),
        pde_mixed_old_logprob=bool(cfg.get("pde_mixed_old_logprob", False)),
    )

    model = GR00T_N1_5_ForRLActionPrediction.from_pretrained(
        model_path,
        cpg_cfg=cpg_cfg,
        torch_dtype=torch_dtype,
        embodiment_tag=cfg.embodiment_tag,  # This tag determines the state encoder and action head to use
        modality_config=modality_config,
        modality_transform=modality_transform,
        denoising_steps=cfg.denoising_steps,
        output_action_chunks=cfg.num_action_chunks,
        obs_converter_type=cfg.obs_converter_type,  # TODO(lx): unify the embodiment data format and obs converter
        tune_visual=False,
        tune_llm=False,
        rl_head_config=cfg.rl_head_config,
    )
    model.to(torch_dtype)
    if cfg.rl_head_config.add_value_head:
        # reinitialize the value head after model loading, or there are nan values in the value head after model loading.
        model.action_head.value_head._init_weights()

    if cfg.rl_head_config.disable_dropout:
        replace_dropout_with_identity(model)

    return model
