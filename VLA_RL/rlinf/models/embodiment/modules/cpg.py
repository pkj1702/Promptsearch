# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DeLock contrastive prompt guidance (CPG) on a flow-matching velocity field.

Shared by the openpi (pi0 / pi0.5) and GR00T N1.5 RL action models so both backends apply
exactly the same guidance rule during rollouts and during the actor's log-prob recomputation.
"""

import torch


def cpg_combine_velocity(
    v_pos: torch.Tensor,
    v_neg: torch.Tensor,
    guidance_scale: float,
    guidance_clip: float | None = None,
    neg_grad: str = "full",
) -> torch.Tensor:
    """DeLock contrastive prompt guidance (arXiv:2604.23121) on the velocity field.

    v = v_neg + w * (v_pos - v_neg)   (w = guidance_scale; w = 1 recovers v_pos)

    With ``guidance_clip = c`` the extrapolation term g = (w - 1) * (v_pos - v_neg) is norm-capped
    per sample (over the whole action chunk) at c * ||v_pos||, mirroring
    ``openpi.models.pi0.Pi0.sample_actions``.

    ``neg_grad``: "full" keeps the gradient through BOTH branches, i.e.
    d v / d theta = w * d v_pos + (1 - w) * d v_neg  (the exact policy gradient of the guided
    policy, as in Flow-GRPO training with CFG on); "detach" stops the gradient through v_neg
    (biased ablation).
    """
    if neg_grad == "detach":
        v_neg = v_neg.detach()
    elif neg_grad != "full":
        raise ValueError(f"cpg_neg_grad must be 'full' or 'detach', got {neg_grad!r}")
    if guidance_clip is None:
        return v_neg + guidance_scale * (v_pos - v_neg)
    g = (guidance_scale - 1.0) * (v_pos - v_neg)
    g_norm = torch.linalg.vector_norm(g, dim=(-2, -1), keepdim=True)
    v_norm = torch.linalg.vector_norm(v_pos, dim=(-2, -1), keepdim=True)
    scale = torch.clamp(guidance_clip * v_norm / (g_norm + 1e-8), max=1.0)
    return v_pos + g * scale
