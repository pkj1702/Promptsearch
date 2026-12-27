from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        cpg_negative_prompt: str | None = None,
        cpg_guidance_scale: float = 3.0,
        cpg_guidance_clip: float | None = None,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
            cpg_negative_prompt: If set, enables DeLock contrastive prompt guidance (CPG): every
                request is run under both the request's own (positive) prompt and this negative
                (trained) prompt, and the vector fields are combined as v_neg + w * (v_pos - v_neg).
                Can be overridden per request via the "cpg_negative_prompt" key in the observation
                (empty string disables CPG for that request). JAX and PyTorch models.
            cpg_guidance_scale: The CPG guidance scale w. Can be overridden per request via the
                "cpg_guidance_scale" key in the observation. w=1 is equivalent to standard inference
                with the positive prompt.
            cpg_guidance_clip: If set, caps the norm of the CPG extrapolation term
                (w - 1) * (v_pos - v_neg) at this multiple of ||v_pos|| (see
                `Pi0.sample_actions`). Can be overridden per request via the "cpg_guidance_clip"
                key in the observation (a negative value disables clipping for that request).
                None (default) disables clipping.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._cpg_negative_prompt = cpg_negative_prompt
        self._cpg_guidance_scale = cpg_guidance_scale
        self._cpg_guidance_clip = cpg_guidance_clip
        self._metadata = {
            **(metadata or {}),
            "cpg": {
                "negative_prompt": cpg_negative_prompt,
                "guidance_scale": cpg_guidance_scale,
                "guidance_clip": cpg_guidance_clip,
            },
        }
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Pop the CPG control keys (if present) before the transforms see the data. Falls back to
        # the policy-level CPG configuration.
        obs = dict(obs)
        cpg_negative_prompt = obs.pop("cpg_negative_prompt", self._cpg_negative_prompt)
        cpg_guidance_scale = obs.pop("cpg_guidance_scale", self._cpg_guidance_scale)
        cpg_guidance_clip = obs.pop("cpg_guidance_clip", self._cpg_guidance_clip)

        # Build the negative-prompt copy from the raw inputs before any transform runs.
        neg_inputs = None
        if cpg_negative_prompt:
            neg_inputs = jax.tree.map(lambda x: x, obs)
            neg_inputs["prompt"] = cpg_negative_prompt

        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        if neg_inputs is not None:
            # DeLock CPG: run the same observation through the transform pipeline with the negative
            # (trained) prompt and pass it to sample_actions alongside the positive observation.
            neg_inputs = self._input_transform(neg_inputs)
            if self._is_pytorch_model:
                neg_inputs = jax.tree.map(
                    lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], neg_inputs
                )
            else:
                neg_inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], neg_inputs)
            sample_kwargs["neg_observation"] = _model.Observation.from_dict(neg_inputs)
            sample_kwargs["cpg_guidance_scale"] = float(cpg_guidance_scale)
            if cpg_guidance_clip is not None and float(cpg_guidance_clip) >= 0:
                sample_kwargs["cpg_guidance_clip"] = float(cpg_guidance_clip)

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
