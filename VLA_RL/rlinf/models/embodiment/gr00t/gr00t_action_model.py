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

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np
import torch
from gr00t.data.dataset import ModalityConfig
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.schema import DatasetMetadata
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.model.action_head.flow_matching_action_head import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from gr00t.model.gr00t_n1 import GR00T_N1_5, GR00T_N1_5_Config
from torch.distributions import Normal
from transformers.feature_extraction_utils import BatchFeature

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.gr00t.simulation_io import (
    ACTION_CONVERSION,
    OBS_CONVERSION,
)
from rlinf.models.embodiment.gr00t.utils import (
    squeeze_dict_values,
    unsqueeze_dict_values,
)
from rlinf.models.embodiment.modules.cpg import cpg_combine_velocity
from rlinf.models.embodiment.modules.explore_noise_net import ExploreNoiseNet
from rlinf.models.embodiment.modules.value_head import ValueHead

LANGUAGE_KEY = "annotation.human.action.task_description"


@dataclass
class GR00TCPGConfig:
    """DeLock contrastive prompt guidance (CPG) kept ON during RL (mirrors the openpi backend's
    cpg_* fields in OpenPi0Config). Every denoising step runs the DiT under the positive prompt
    (env task language or ``prompt_override``) and under ``negative_prompt`` and combines the
    velocities with ``cpg_combine_velocity``; the stochastic Flow-SDE transition is applied to the
    guided velocity, so the actor's log-prob recomputation uses the same guided policy."""

    enable: bool = False
    negative_prompt: str = ""  # trained instruction (negative-prompt method) or " " (null prompt)
    guidance_scale: float = 1.0  # w for train rollouts + log-prob recomputation
    eval_guidance_scale: float | None = None  # w for eval rollouts (None = guidance_scale)
    guidance_clip: float | None = None  # norm cap c on the extrapolation term; None = plain CPG
    neg_grad: str = "full"  # "full" (gradient through both branches) | "detach" (ablation)
    prompt_override: str | None = None  # replaces the env task description as the positive prompt
    # Reproduce the text formatting of gr00t's Gr00tPolicy / inference_service (used by every GR00T
    # prompt-search / sweep evaluation): there the per-sample language arrives as a length-1 numpy
    # array, GR00TTransform._prepare_language only unwraps python lists, so the Eagle processor
    # tokenizes str(np.array([prompt])) == "['prompt']" (2 extra tokens). Training used the bare
    # string. True = same tokens as the evaluation server (comparable success rates); False = bare.
    language_nested: bool = True
    # PDE baseline (Prompt-Driven_Exploration.md, Alg. 1 line 7 / App. A.3 eq. 11-12): mixed
    # backpropagation. The rollout records the canonical prompt's Eagle tokens next to the rollout
    # prompt's (the env samples the rollout prompt per episode, see rlinf/envs/pde_prompt_mixer.py);
    # the actor's new log-prob becomes 0.5*log pi(a|o,p_g) + 0.5*log pi(a|o,p) while the old
    # log-prob stays the rollout prompt's. Gradients flow through both prompt branches.
    pde_canonical_prompt: str | None = None
    pde_mixed_backprop: bool = False
    # Deviation switch (NOT in the paper): also mix the OLD log-prob, i.e. the rollout records
    # log pi_old(a|o,p_g) for the training denoise step and the PPO ratio becomes
    # exp(0.5*(new_pg + new_p) - 0.5*(old_pg + old_p)), which is 1 at theta_old. With the paper's
    # eq. 12 (old = rollout prompt only) and CPG w=3 the two prompt branches differ by ~1 sigma per
    # action dim, so pool-prompt samples start at |log ratio| ~ 9 and are fully clipped (no gradient).
    pde_mixed_old_logprob: bool = False

    def scale(self, mode: str) -> float:
        if mode == "eval" and self.eval_guidance_scale is not None:
            return float(self.eval_guidance_scale)
        return float(self.guidance_scale)


class FlowMatchingActionHeadForRLActionPrediction(FlowmatchingActionHead):
    def __init__(
        self,
        config: FlowmatchingActionHeadConfig,
        rl_head_config: dict[str, Any],
        output_action_chunks: int,
        valid_action_dim: int,
        cpg_cfg: Optional[GR00TCPGConfig] = None,
    ):
        super().__init__(config)
        self.action_chunk = output_action_chunks
        self.rl_config = rl_head_config
        self.cpg_cfg = cpg_cfg if cpg_cfg is not None else GR00TCPGConfig()
        self.padding_value = rl_head_config.padding_value
        self.valid_action_dim = valid_action_dim

        if self.rl_config.use_vlm_value:
            proj_width = 2048
        else:
            proj_width = 3584

        if self.rl_config.add_value_head:
            self.value_head = ValueHead(
                input_dim=proj_width,
                hidden_sizes=(1024, 512, 256),
                output_dim=1,
                activation="relu",
                bias_last=True,
            )

        if self.rl_config.noise_method == "reinflow":
            self.reinflow_explore_noise_net = ExploreNoiseNet(
                in_dim=self.hidden_size,
                out_dim=self.config.action_dim,
                hidden_dims=[128, 64],
                activation_type="tanh",
                noise_logvar_range=[0.08, 0.16],
                noise_scheduler_type="learn",
            )

    def get_logprob_norm(self, sample, mu, sigma):
        if self.rl_config.safe_get_logprob:
            dist = Normal(loc=mu, scale=sigma)
            return dist.log_prob(sample)
        else:
            # logprob = log p(x|mu,sigma) = -log(sigma) - 0.5 * log(2 * pi) - 0.5 * ((x - mu) / sigma) ** 2
            mask = sigma == 0
            sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
            constant_term = -torch.log(sigma_safe) - 0.5 * torch.log(
                2 * torch.pi * torch.ones_like(sample)
            )
            exponent_term = -0.5 * torch.pow((sample - mu) / sigma_safe, 2)
            log_prob = constant_term + exponent_term
            log_prob = torch.where(mask, torch.zeros_like(log_prob), log_prob)
            return log_prob

    def sample_mean_var_val(
        self,
        vl_embs: torch.Tensor,
        denoise_steps: int,
        x_t: torch.Tensor,
        embodiment_id: int,
        state_features: torch.Tensor,
        idx: Optional[int | torch.Tensor],
        mode: Literal["train", "eval"] = "train",
        compute_values=False,
        vl_embs_neg: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
    ):
        """
        Sample the mean, variance and value of the action at a given timestep.
        ``vl_embs_neg`` (CPG): processed backbone features of the negative prompt; when given, the
        velocity is v_neg + w * (v_pos - v_neg) with w = ``guidance_scale`` (same noise / timestep /
        state tokens for both branches, as in FlowmatchingActionHead.get_action_cpg).
        Rollout sample (idx is int) and actor get_log_prob_value (idx is tensor) will load this function.
        Pay attention: The time notation of gr00t is different from openpi.
        In gr00t, the time is from 0 to 1, while in openpi, the time is from 1 to 0.
        """
        # expand the shape
        bsize = vl_embs.shape[0]
        device = vl_embs.device
        if isinstance(idx, int):
            idx = torch.tensor(idx).expand(bsize)
        # build parameters
        if self.rl_config.noise_anneal:
            # noise annealing
            noise_start, noise_end, anneal_steps = self.rl_config.noise_params
            noise_level = (
                noise_start
                + (noise_end - noise_start)
                * min(self.global_step, anneal_steps)
                / anneal_steps
            )
            noise_level = torch.tensor(noise_level).to(device)
        else:
            # fixed noise level
            noise_level = torch.tensor(self.rl_config.noise_level).to(device)

        # Optional fp32 integrator: the DiT runs in the model dtype (bf16) but the Euler / Flow-SDE
        # update, the sampled chain and the log-probs are kept in fp32. In pure bf16 the
        # x0_pred/x1_pred re-combination adds several roundings per denoising step (~1e-2 on N(0,1)
        # latents), which CPG extrapolation (w=3) amplifies; the reference Gr00tPolicy path does not
        # accumulate this error. Default False = stock RLinf behaviour.
        fp32_sampler = bool(self.rl_config.get("fp32_sampler", False))
        compute_dtype = vl_embs.dtype
        math_dtype = torch.float32 if fp32_sampler else compute_dtype

        # velocity prediction
        t_cont = idx / float(denoise_steps)
        timesteps_tensor = (
            (t_cont * self.num_timestep_buckets).to(torch.int64).to(device)
        )
        action_features = self.action_encoder(
            x_t.to(compute_dtype), timesteps_tensor, embodiment_id
        )
        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=device
            )
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(
            vl_embs.shape[0], -1, -1
        )
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)

        model_output, v_t = self._predict_velocity(
            sa_embs, vl_embs, timesteps_tensor, embodiment_id
        )
        if vl_embs_neg is not None:
            _, v_neg = self._predict_velocity(
                sa_embs, vl_embs_neg, timesteps_tensor, embodiment_id
            )
            v_t = cpg_combine_velocity(
                v_t,
                v_neg,
                guidance_scale,
                self.cpg_cfg.guidance_clip,
                self.cpg_cfg.neg_grad,
            )
        v_t = v_t.to(math_dtype)
        x_t = x_t.to(math_dtype)
        noise_level = noise_level.to(math_dtype)

        timesteps = torch.linspace(
            0, 1, denoise_steps + 1, device=device, dtype=math_dtype
        )
        t_input = timesteps[idx]
        delta = timesteps[idx + 1] - timesteps[idx]
        delta = delta[:, None, None].expand_as(x_t)
        t_input = t_input[:, None, None].expand_as(x_t)
        # Emphasize: In Gr00t, x0: noise, x1: data.
        x0_pred = x_t - v_t * t_input
        x1_pred = x_t + v_t * (1 - t_input)

        if mode == "eval":
            x0_weight = 1 - (t_input + delta)
            x1_weight = (
                t_input + delta
            )  # notice the plus here, it's different from openpi.
            x_t_std = torch.zeros_like(t_input)
        elif mode == "train":
            if self.rl_config.noise_method == "flow_sde":
                sigmas = (
                    noise_level
                    * torch.sqrt(
                        (1 - timesteps)
                        / torch.where(timesteps == 0, timesteps[1], timesteps)
                    )[:-1]
                )
                sigma_i = sigmas[idx][:, None, None].expand_as(x_t)
                x0_weight = (
                    torch.ones_like(t_input)
                    - (t_input + delta)
                    - sigma_i**2 * delta / (2 * (1 - t_input))
                )
                x1_weight = t_input + delta
                x_t_std = torch.sqrt(delta) * sigma_i
            elif self.rl_config.noise_method == "flow_cps":
                pi = torch.pi
                cos_term = torch.cos(pi * noise_level / 2).to(device)
                sin_term = torch.sin(pi * noise_level / 2).to(device)
                x0_weight = (torch.ones_like(t_input) - (t_input + delta)) * cos_term
                x1_weight = t_input + delta
                x_t_std = (1 - (t_input + delta)) * sin_term
            elif self.rl_config.noise_method == "reinflow":
                x0_weight = 1 - (t_input + delta)
                x1_weight = t_input + delta
                x_t_std = self.reinflow_explore_noise_net(model_output)
            else:
                raise ValueError(f"Invalid noise method: {self.rl_config.noise_method}")
        # In eval, this equals to x_t_mean = x_t + v*dt(dt>0).
        x_t_mean = x0_pred * x0_weight + x1_pred * x1_weight
        return x_t_mean, x_t_std

    def _predict_velocity(self, sa_embs, vl_embs, timesteps_tensor, embodiment_id):
        """One DiT pass conditioned on ``vl_embs``; returns (model_output, velocity)."""
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            timestep=timesteps_tensor,
        )
        model_output = model_output[:, -self.action_horizon :]
        v_t = self.action_decoder(model_output, embodiment_id)
        return model_output, v_t

    def _neg_vl_embs(self, neg_backbone_output):
        if neg_backbone_output is None:
            return None
        return self.process_backbone_output(neg_backbone_output).backbone_features

    def get_rl_action(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        mode: Literal["train", "eval"] = "train",
        compute_values=True,
        neg_backbone_output: Optional[BatchFeature] = None,
    ) -> BatchFeature:
        backbone_output = self.process_backbone_output(backbone_output)
        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        vl_embs_neg = self._neg_vl_embs(neg_backbone_output)
        guidance_scale = self.cpg_cfg.scale(mode)
        embodiment_id = action_input.embodiment_id
        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        sampler_dtype = (
            torch.float32
            if bool(self.rl_config.get("fp32_sampler", False))
            else vl_embs.dtype
        )
        x_t = torch.randn(
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=sampler_dtype,
            device=device,
        )

        chains = [x_t]
        log_probs = []

        if self.rl_config.joint_logprob:
            initial_log_prob = self.get_logprob_norm(
                x_t, torch.zeros_like(x_t), torch.ones_like(x_t)
            )
            log_probs.append(initial_log_prob)

        num_steps = self.num_inference_timesteps
        # determine the denoise step for the logprob calculation
        if mode == "train":
            if self.rl_config.joint_logprob:
                denoise_inds = torch.arange(num_steps)
            else:
                if self.rl_config.noise_method == "flow_sde":
                    if self.rl_config.ignore_last:
                        denoise_inds = torch.tensor(
                            [random.randint(0, num_steps - 2)] * num_steps
                        )
                    else:
                        denoise_inds = torch.tensor(
                            [random.randint(0, num_steps - 1)] * num_steps
                        )
                elif self.rl_config.noise_method == "flow_cps":
                    # the last denoising step of the flow-cps is deterministic
                    denoise_inds = torch.tensor(
                        [random.randint(0, num_steps - 1)] * num_steps
                    )
                elif self.rl_config.noise_method == "reinflow":
                    denoise_inds = torch.tensor(
                        [random.randint(0, num_steps - 1)] * num_steps
                    )
        else:
            denoise_inds = torch.tensor([-1] * num_steps)
        denoise_inds = denoise_inds[None].repeat(batch_size, 1)

        # Run denoising steps.
        for idx in range(num_steps):
            if idx == denoise_inds[0][idx]:
                x_t_mean, x_t_std = self.sample_mean_var_val(
                    vl_embs=vl_embs,
                    idx=idx,
                    x_t=x_t,
                    embodiment_id=embodiment_id,
                    state_features=state_features,
                    mode="train",
                    denoise_steps=num_steps,
                    compute_values=compute_values,
                    vl_embs_neg=vl_embs_neg,
                    guidance_scale=guidance_scale,
                )
            else:
                x_t_mean, x_t_std = self.sample_mean_var_val(
                    vl_embs=vl_embs,
                    idx=idx,
                    x_t=x_t,
                    embodiment_id=embodiment_id,
                    state_features=state_features,
                    mode="eval",
                    denoise_steps=num_steps,
                    compute_values=compute_values,
                    vl_embs_neg=vl_embs_neg,
                    guidance_scale=guidance_scale,
                )

            x_t = x_t_mean + self.sample_noise(x_t.shape, device, x_t_mean.dtype) * x_t_std
            log_prob = self.get_logprob_norm(x_t, x_t_mean, x_t_std)

            chains.append(x_t)
            log_probs.append(log_prob)

        x_0 = x_t
        chains = torch.stack(chains, dim=1)
        log_probs = torch.stack(log_probs, dim=1)[
            :, :, : self.action_chunk, : self.valid_action_dim
        ]
        if compute_values:
            values = self.get_value(vl_embs, state_features)
            values = values[:, None]
        else:
            values = torch.zeros((batch_size, 1), device=device, dtype=vl_embs.dtype)

        return BatchFeature(
            data={"action_pred": x_0}
        ), {  # this is for gr00t validity check
            "actions": x_0,
            "action_pred": x_0,
            "chains": chains,
            "prev_logprobs": log_probs,
            "prev_values": values,
            "denoise_inds": denoise_inds,
        }

    def forward(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        chains,
        denoise_inds,
        compute_values=True,
        neg_backbone_output: Optional[BatchFeature] = None,
    ):
        backbone_output = self.process_backbone_output(backbone_output)
        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        vl_embs_neg = self._neg_vl_embs(neg_backbone_output)
        guidance_scale = self.cpg_cfg.scale("train")
        embodiment_id = action_input.embodiment_id
        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]

        chains_log_probs = []

        if self.rl_config.joint_logprob:
            num_steps = self.config.num_steps
            initial_log_prob = self.get_logprob_norm(
                chains[:, 0],
                torch.zeros_like(chains[:, 0]),
                torch.ones_like(chains[:, 0]),
            )
            chains_log_probs.append(initial_log_prob)
        else:
            num_steps = 1
        for idx in range(num_steps):
            denoise_ind = denoise_inds[:, idx]
            chains_pre = chains[torch.arange(batch_size), denoise_ind]
            chains_next = chains[torch.arange(batch_size), denoise_ind + 1]
            x_t_mean, x_t_std = self.sample_mean_var_val(
                vl_embs=vl_embs,
                idx=denoise_ind,
                x_t=chains_pre,
                embodiment_id=embodiment_id,
                state_features=state_features,
                mode="train",
                denoise_steps=self.num_inference_timesteps,
                compute_values=compute_values,
                vl_embs_neg=vl_embs_neg,
                guidance_scale=guidance_scale,
            )
            log_probs = self.get_logprob_norm(chains_next, x_t_mean, x_t_std)
            chains_log_probs.append(log_probs)

        chains_log_probs = torch.stack(chains_log_probs, dim=1)
        if compute_values:
            chains_values = self.get_value(vl_embs, state_features)
            chains_values = chains_values[:, None]
        else:
            chains_values = torch.zeros(
                (batch_size, 1), device=chains_log_probs.device, dtype=vl_embs.dtype
            )  # (B, 1)
        return chains_log_probs, chains_values

    def sample_noise(self, shape, device, dtype=torch.bfloat16):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=dtype,
            device=device,
        )

    def get_value(self, vl_embs, state_features):
        # TODO: add value vlm mode param
        bsize = vl_embs.shape[0]
        mask_length = vl_embs.shape[1]
        if self.rl_config.value_vlm_mode == "mean_token":
            prefix_mask = [True] * mask_length
        elif self.rl_config.value_vlm_mode == "last_token":
            prefix_mask = [False] * (mask_length - 1) + [True] * 1
        elif self.rl_config.value_vlm_mode == "first_token":
            prefix_mask = [True] * 1 + [False] * (mask_length - 1)
        vl_embs_value = vl_embs[:, prefix_mask, :]
        vl_embs_value = vl_embs_value.mean(dim=1, keepdim=False)
        # vl_embs_value = vl_embs_value.to(dtype=torch.float32)
        state_features_value = state_features.reshape(bsize, -1)
        if self.rl_config.use_vlm_value:
            value_embs = vl_embs_value
        else:
            value_embs = torch.cat((vl_embs_value, state_features_value), dim=1)
        values_vlm = self.value_head(value_embs)[:, 0]
        return values_vlm


class GR00T_N1_5_ForRLActionPrediction(GR00T_N1_5, BasePolicy):
    """
    GR00T_N1_5 model for reinforcement learning action prediction.
    It's a combination of the Gr00tPolicy and GR00T_N1_5 model.

    Notes:
        - Device is handled by huggingface worker.
        - EmbodimentTag determines the state encoder and action head to use.
          we use "new_embodiment" reserved by gr00t.

    """

    _no_split_modules = [
        "Eagle2_5_VLForConditionalGeneration",
        "FlowMatchingActionHeadForRLActionPrediction",
        "TimestepEncoder",
        "TimestepEmbedding",
        "ValueHead",
    ]

    def __init__(
        self,
        config: GR00T_N1_5_Config,
        rl_head_config: dict[str, Any],
        local_model_path: str,
        embodiment_tag: Union[str, EmbodimentTag],
        modality_config: dict[str, ModalityConfig],
        modality_transform: ComposedModalityTransform,
        compute_dtype: torch.dtype = torch.bfloat16,
        denoising_steps: Optional[int] = None,
        obs_converter_type: str = "libero",
        output_action_chunks: int = 1,
        cpg_cfg: Optional[GR00TCPGConfig] = None,
    ):
        super().__init__(config, local_model_path)
        self.cpg_cfg = cpg_cfg if cpg_cfg is not None else GR00TCPGConfig()

        self.padding_value = rl_head_config.padding_value
        self._modality_config = modality_config  # ModalityConfig(delta_indices=[0], modality_keys=['video.ego_view'])
        self._modality_transform = modality_transform
        self.model_path = Path(local_model_path)
        self.compute_dtype = compute_dtype
        self.output_action_chunks = output_action_chunks
        self.model_path = Path(local_model_path)

        # Convert string embodiment tag to EmbodimentTag enum if needed
        if isinstance(embodiment_tag, str):
            self.embodiment_tag = EmbodimentTag(embodiment_tag)
        else:
            self.embodiment_tag = embodiment_tag

        if denoising_steps is not None:
            if hasattr(self, "action_head") and hasattr(
                self.action_head, "num_inference_timesteps"
            ):
                self.action_head.num_inference_timesteps = denoising_steps

        self.obs_convert_fn = OBS_CONVERSION[obs_converter_type]
        self.action_convert_fn = ACTION_CONVERSION[obs_converter_type]
        self._load_metadata(self.model_path / "experiment_cfg")

        # The param loading is after construction in from_pretrained(), so it should be safe to to so.
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)
        self.action_head = FlowMatchingActionHeadForRLActionPrediction(
            action_head_cfg,
            rl_head_config,
            output_action_chunks,
            self.valid_action_dim,
            cpg_cfg=self.cpg_cfg,
        )

    def eval(self):
        self._modality_transform.eval()
        super().eval()

    def _check_state_is_batched(self, obs: dict[str, Any]) -> bool:
        for k, v in obs.items():
            if "state" in k and len(v.shape) < 3:  # (B, Time, Dim)
                return False
        return True

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        else:
            raise NotImplementedError

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        compute_logprobs: bool = True,
        compute_entropy: bool = False,
        compute_values: bool = True,
        use_cache: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        normalized_input = {
            "state": forward_inputs["state"],
            "state_mask": forward_inputs["state_mask"],
            "eagle_input_ids": forward_inputs["eagle_input_ids"],
            "eagle_attention_mask": forward_inputs["eagle_attention_mask"],
            "eagle_pixel_values": forward_inputs["eagle_pixel_values"].reshape(
                -1, *forward_inputs["eagle_pixel_values"].shape[2:]
            ),
            "eagle_image_sizes": forward_inputs["eagle_image_sizes"].reshape(
                -1, *forward_inputs["eagle_image_sizes"].shape[2:]
            ),
            "embodiment_id": forward_inputs["embodiment_id"],
        }
        backbone_inputs, action_inputs = self.prepare_input(
            self._trim_eagle_padding(normalized_input)
        )
        backbone_outputs = self.backbone(backbone_inputs)
        neg_backbone_outputs = None
        if self.cpg_cfg.enable:
            # Negative-prompt tokens recorded at rollout time -> old/new log-probs use the same prompts.
            if "neg_eagle_input_ids" not in forward_inputs:
                raise ValueError("CPG is enabled but forward_inputs has no neg_eagle_input_ids")
            neg_backbone_outputs = self._neg_backbone(
                normalized_input,
                forward_inputs["neg_eagle_input_ids"],
                forward_inputs["neg_eagle_attention_mask"],
            )

        chains = forward_inputs["chains"]
        denoise_inds = forward_inputs["denoise_inds"]
        log_probs, value_t = self.action_head(
            backbone_output=backbone_outputs,
            action_input=action_inputs,
            chains=chains,
            denoise_inds=denoise_inds,
            compute_values=compute_values,
            neg_backbone_output=neg_backbone_outputs,
        )
        if self.cpg_cfg.pde_mixed_backprop and "canon_eagle_input_ids" in forward_inputs:
            # PDE mixed backpropagation (eq. 11): same chains / noise / negative branch, positive
            # prompt = canonical. Values stay from the rollout-prompt branch.
            canon_backbone_outputs = self._neg_backbone(
                normalized_input,
                forward_inputs["canon_eagle_input_ids"],
                forward_inputs["canon_eagle_attention_mask"],
            )
            canon_log_probs, _ = self.action_head(
                backbone_output=canon_backbone_outputs,
                action_input=action_inputs,
                chains=chains,
                denoise_inds=denoise_inds,
                compute_values=False,
                neg_backbone_output=neg_backbone_outputs,
            )
            log_probs = 0.5 * (log_probs + canon_log_probs)

        log_probs = log_probs[
            :,
            :,
            : self.action_head.action_chunk,
            : self.valid_action_dim,
        ]
        # post process
        if self.action_head.rl_config.joint_logprob:
            log_probs = log_probs.mean(dim=1)
            prev_logprobs = kwargs["prev_logprobs"].mean(dim=1)
        else:
            bsize = log_probs.shape[0]
            log_probs = log_probs[:, 0]
            prev_logprobs = kwargs["prev_logprobs"]
            prev_logprobs = prev_logprobs[
                torch.arange(bsize),
                denoise_inds[:, 0],
                : self.action_head.action_chunk,
                : self.valid_action_dim,
            ]
            if self.cpg_cfg.pde_mixed_old_logprob and "canon_prev_logprobs" in forward_inputs:
                prev_logprobs = 0.5 * (
                    prev_logprobs + forward_inputs["canon_prev_logprobs"].to(prev_logprobs.dtype)
                )
        value_t = value_t.mean(dim=-1, keepdim=False)

        return {
            "logprobs": log_probs.float(),
            "prev_logprobs": prev_logprobs.float(),
            "values": value_t,
            "entropy": None,
        }

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs,
        mode: Literal["train", "eval"] = "train",
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        # Here we have a source causing tiny inference-training inconsistency,
        # force convert the state to bf16 then back to float32 to reproduce the info loss in training.
        env_obs["states"] = env_obs["states"].to(torch.bfloat16)
        env_obs["states"] = env_obs["states"].cpu().float()

        observations = self.obs_convert_fn(env_obs)
        n_obs = len(observations[LANGUAGE_KEY])
        if self.cpg_cfg.prompt_override is not None:
            observations[LANGUAGE_KEY] = [self.cpg_cfg.prompt_override] * n_obs
        wrap = (lambda p: [p]) if self.cpg_cfg.language_nested else (lambda p: p)
        observations[LANGUAGE_KEY] = [wrap(p) for p in observations[LANGUAGE_KEY]]

        # CPG: the negative prompt goes through the SAME modality transform (Eagle processor) as the
        # positive one. The composed transform mutates its input (dict + possibly arrays), so the
        # negative copy is built (arrays deep-copied) BEFORE the positive transform runs.
        neg_input = None
        if self.cpg_cfg.enable:
            neg_observations = {
                k: (v.copy() if isinstance(v, np.ndarray) else list(v))
                for k, v in observations.items()
            }
            neg_observations[LANGUAGE_KEY] = [wrap(self.cpg_cfg.negative_prompt)] * n_obs
            neg_normalized = self._prepare_normalized_input(neg_observations)
            neg_input = {
                "eagle_input_ids": neg_normalized["eagle_input_ids"],
                "eagle_attention_mask": neg_normalized["eagle_attention_mask"],
            }

        # PDE mixed backprop: canonical-prompt tokens recorded next to the rollout prompt's (built
        # from the still-unmutated observations, like the negative copy above).
        canon_input = None
        if self.cpg_cfg.pde_mixed_backprop and self.cpg_cfg.pde_canonical_prompt is not None:
            canon_observations = {
                k: (v.copy() if isinstance(v, np.ndarray) else list(v))
                for k, v in observations.items()
            }
            canon_observations[LANGUAGE_KEY] = [
                wrap(self.cpg_cfg.pde_canonical_prompt)
            ] * n_obs
            canon_normalized = self._prepare_normalized_input(canon_observations)
            canon_input = {
                "eagle_input_ids": canon_normalized["eagle_input_ids"],
                "eagle_attention_mask": canon_normalized["eagle_attention_mask"],
            }

        is_batch = self._check_state_is_batched(observations)
        normalized_input = self._prepare_normalized_input(observations)

        normalized_action, result = self._get_rl_action(
            normalized_input, mode=mode, neg_input=neg_input, canon_input=canon_input
        )
        unnormalized_action = self._get_unnormalized_action(normalized_action)

        if not is_batch:
            unnormalized_action = squeeze_dict_values(unnormalized_action)

        raw_action = self.action_convert_fn(
            unnormalized_action, chunk_size=self.output_action_chunks
        )

        return torch.from_numpy(raw_action), result

    def _prepare_normalized_input(self, observations: dict[str, Any]) -> dict[str, Any]:
        """obs dict (gr00t keys) -> model inputs: modality transform, bf16 cast, eagle id/mask padding."""
        # Create a copy to avoid mutating input
        obs_copy = observations.copy()

        is_batch = self._check_state_is_batched(obs_copy)
        if not is_batch:
            obs_copy = unsqueeze_dict_values(obs_copy)

        # Convert to numpy arrays
        for k, v in obs_copy.items():
            if not isinstance(v, np.ndarray):
                obs_copy[k] = np.array(v)

        normalized_input = self.apply_transforms(obs_copy)

        for key in normalized_input:
            if normalized_input[key].dtype == torch.float32:
                normalized_input[key] = normalized_input[key].to(torch.bfloat16)

        normalized_input["eagle_input_ids"] = torch.nn.functional.pad(
            normalized_input["eagle_input_ids"],
            pad=(0, self.padding_value - normalized_input["eagle_input_ids"].shape[-1]),
            mode="constant",
            value=0,
        )
        normalized_input["eagle_attention_mask"] = torch.nn.functional.pad(
            normalized_input["eagle_attention_mask"],
            pad=(
                0,
                self.padding_value - normalized_input["eagle_attention_mask"].shape[-1],
            ),
            mode="constant",
            value=0,
        )
        return normalized_input

    @staticmethod
    def _trim_eagle_padding(normalized_input: dict[str, Any]) -> dict[str, Any]:
        """Drop the right-padding of eagle_input_ids / eagle_attention_mask (padded to
        rl_head_config.padding_value for collation) down to the longest real sequence in the batch.

        The GR00T DiT cross-attends to EVERY backbone token (cross_attention_dit.py ignores
        encoder_attention_mask), so padded positions would be attended as if they were real tokens.
        The DeLock checkpoints were fine-tuned on a single instruction (no padding inside a batch) and
        served without padding, so the padded prefix is a distribution shift (T5: 0/10 with 20 attended
        pad tokens vs 2/10 for the reference Gr00tPolicy on the same env). Trimming makes the rollout /
        log-prob forward identical to the reference inference path. Both callers (rollout and the
        actor's log-prob recomputation) trim the same stored tensors, so old/new log-probs stay
        consistent."""
        mask = normalized_input["eagle_attention_mask"]
        length = int(mask.sum(dim=-1).max().item())
        if length <= 0 or length >= mask.shape[-1]:
            return normalized_input
        trimmed = dict(normalized_input)
        trimmed["eagle_input_ids"] = normalized_input["eagle_input_ids"][:, :length]
        trimmed["eagle_attention_mask"] = mask[:, :length]
        return trimmed

    def _neg_backbone(self, normalized_input, neg_eagle_input_ids, neg_eagle_attention_mask):
        """Backbone (Eagle VLM) pass under the negative prompt: same images / state as the positive
        branch, only eagle_input_ids / eagle_attention_mask differ."""
        neg_normalized = dict(normalized_input)
        neg_normalized["eagle_input_ids"] = neg_eagle_input_ids
        neg_normalized["eagle_attention_mask"] = neg_eagle_attention_mask
        neg_backbone_inputs, _ = self.prepare_input(self._trim_eagle_padding(neg_normalized))
        return self.backbone(neg_backbone_inputs)

    def apply_transforms(self, obs: dict[str, Any]) -> dict[str, Any]:
        """
        Apply transforms to the observation.

        Args:
            obs (Dict[str, Any]): The observation to transform.

        Returns:
            Dict[str, Any]: The transformed observation.
        """
        # Ensure correct dimensions before applying transforms
        return self._modality_transform(obs)

    def unapply_transforms(self, action: dict[str, Any]) -> dict[str, Any]:
        """
        Unapply transforms to the action.

        Args:
            action (Dict[str, Any]): The action to unapply transforms to.

        Returns:
            Dict[str, Any]: The untransformed action.
        """
        return self._modality_transform.unapply(action)

    def _get_rl_action(
        self,
        normalized_input: dict[str, Any],
        mode: Literal["train", "eval"] = "train",
        neg_input: Optional[dict[str, torch.Tensor]] = None,
        canon_input: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        # We expand get_action() and replace action head inference with RL inference.
        backbone_inputs, action_inputs = self.prepare_input(
            self._trim_eagle_padding(normalized_input)
        )
        # Because the behavior of backbones remains the same for training and inference, we can use `forward` for backbones.
        backbone_outputs = self.backbone(backbone_inputs)
        neg_backbone_outputs = None
        if neg_input is not None:
            neg_backbone_outputs = self._neg_backbone(
                normalized_input,
                neg_input["eagle_input_ids"],
                neg_input["eagle_attention_mask"],
            )
        action_head_outputs, rlinf_outputs = self.action_head.get_rl_action(
            backbone_outputs,
            action_inputs,
            mode=mode,
            neg_backbone_output=neg_backbone_outputs,
        )
        actions = rlinf_outputs["actions"]
        canon_prev_logprobs = None
        if (
            canon_input is not None
            and self.cpg_cfg.pde_mixed_old_logprob
            and mode == "train"
        ):
            # log pi_old(a|o,p_g) of the sampled chain at the training denoise step (same code path
            # as the actor's recomputation), so the mixed old log-prob can be formed in the actor.
            if self.action_head.rl_config.joint_logprob:
                raise NotImplementedError("pde_mixed_old_logprob with joint_logprob")
            canon_backbone_outputs = self._neg_backbone(
                normalized_input,
                canon_input["eagle_input_ids"],
                canon_input["eagle_attention_mask"],
            )
            canon_log_probs, _ = self.action_head(
                backbone_output=canon_backbone_outputs,
                action_input=action_inputs,
                chains=rlinf_outputs["chains"],
                denoise_inds=rlinf_outputs["denoise_inds"],
                compute_values=False,
                neg_backbone_output=neg_backbone_outputs,
            )
            canon_prev_logprobs = canon_log_probs[
                :, 0, : self.action_head.action_chunk, : self.valid_action_dim
            ]
        self.validate_data(action_head_outputs, backbone_outputs, is_training=False)
        actions = actions.float()

        forward_inputs = {
            "chains": rlinf_outputs["chains"],
            "denoise_inds": rlinf_outputs["denoise_inds"],
            **normalized_input,
        }
        bsize = normalized_input["state"].shape[0]
        forward_inputs["eagle_pixel_values"] = normalized_input[
            "eagle_pixel_values"
        ].reshape(
            bsize, self.image_nums, *normalized_input["eagle_pixel_values"].shape[1:]
        )
        forward_inputs["eagle_image_sizes"] = normalized_input[
            "eagle_image_sizes"
        ].reshape(
            bsize, self.image_nums, *normalized_input["eagle_image_sizes"].shape[1:]
        )
        if neg_input is not None:
            forward_inputs["neg_eagle_input_ids"] = neg_input["eagle_input_ids"]
            forward_inputs["neg_eagle_attention_mask"] = neg_input["eagle_attention_mask"]
        if canon_input is not None:
            forward_inputs["canon_eagle_input_ids"] = canon_input["eagle_input_ids"]
            forward_inputs["canon_eagle_attention_mask"] = canon_input["eagle_attention_mask"]
        if canon_prev_logprobs is not None:
            forward_inputs["canon_prev_logprobs"] = canon_prev_logprobs

        result = {
            "prev_logprobs": rlinf_outputs["prev_logprobs"],
            "prev_values": rlinf_outputs["prev_values"],
            "forward_inputs": forward_inputs,
        }

        return actions, result

    def _get_action_from_normalized_input(
        self, normalized_input: dict[str, Any]
    ) -> torch.Tensor:
        # Set up autocast context if needed
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=self.compute_dtype),
        ):
            model_pred = self.get_action(normalized_input)

        normalized_action = model_pred["action_pred"].float()
        return normalized_action

    def _get_unnormalized_action(
        self, normalized_action: torch.Tensor
    ) -> dict[str, Any]:
        return self.unapply_transforms({"action": normalized_action.cpu()})

    def _load_metadata(self, exp_cfg_dir: Path):
        """Load the transforms for the model."""
        # Load metadata for normalization stats
        metadata_path = exp_cfg_dir / "metadata.json"
        with open(metadata_path, "r") as f:
            metadatas = json.load(f)

        # Get metadata for the specific embodiment
        metadata_dict = metadatas.get(self.embodiment_tag.value)
        if metadata_dict is None:
            raise ValueError(
                f"No metadata found for embodiment tag: {self.embodiment_tag.value}",
                f"make sure the metadata.json file is present at {metadata_path}",
            )

        metadata = DatasetMetadata.model_validate(metadata_dict)

        self._modality_transform.set_metadata(metadata)
        self.metadata = metadata

        # calculate real intput action dim for rl learning.
        valid_action_dim = 0
        for v in metadata.modalities.action.values():
            valid_action_dim += v.shape[0]
        self.valid_action_dim = valid_action_dim

        self.image_nums = len(metadata.modalities.video.keys())
