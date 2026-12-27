# Copyright 2026 The RLinf Authors.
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
"""Prompt-Driven Exploration (PDE) baseline: prompt-pool mixture sampling with the adaptive
mixture coefficient of App. A.3 (eq. 8-10 of Prompt-Driven_Exploration.md).

    p ~ alpha_t * delta_{p_g} + (1 - alpha_t) * Uniform(P^g)            (8)
    s_bar_t = beta * s_t^{(p_g)} + (1 - beta) * s_bar_{t-1}              (9)
    alpha_t = clip(s_bar_t / c, alpha_min, 1)                            (10)

One mixer lives in every LiberoEnv stage of the env worker; the env worker merges the per-stage
canonical-prompt statistics once per PPO iteration (``finish_iteration``) so all stages share the
same alpha. Paper defaults (Table 3): alpha_min 0.05, beta 0.3, c 0.5, eta > 0 (pool = every
searched prompt with nonzero success).
"""

from __future__ import annotations

import numpy as np


class PDEPromptMixer:
    def __init__(
        self,
        canonical: str,
        pool: list[str],
        alpha_min: float = 0.05,
        beta: float = 0.3,
        c: float = 0.5,
        seed: int = 0,
        alpha_init: float | None = None,
    ):
        if not pool:
            raise ValueError("PDE prompt pool is empty")
        self.canonical = canonical
        self.pool = [p for p in pool if p != canonical]
        if not self.pool:
            raise ValueError("PDE prompt pool contains only the canonical prompt")
        self.alpha_min = float(alpha_min)
        self.beta = float(beta)
        self.c = float(c)
        self.s_bar = 0.0  # EMA of canonical-prompt success (starts at 0 -> alpha_1 = alpha_min)
        self.alpha = self.alpha_min if alpha_init is None else float(alpha_init)
        self.iteration = 0
        self._rng = np.random.default_rng(seed)
        self.reset_counts()

    # ---- sampling -------------------------------------------------------------------------
    def sample(self, n: int) -> list[str]:
        out = []
        for _ in range(n):
            if self._rng.random() < self.alpha:
                out.append(self.canonical)
            else:
                out.append(self.pool[int(self._rng.integers(len(self.pool)))])
        return out

    def is_canonical(self, prompt: str) -> bool:
        return prompt == self.canonical

    # ---- per-episode bookkeeping ----------------------------------------------------------
    def reset_counts(self):
        self.canon_n = 0
        self.canon_succ = 0
        self.pool_n = 0
        self.pool_succ = 0
        self.pool_stats = {p: [0, 0] for p in self.pool}  # prompt -> [episodes, successes]

    def record(self, prompts, successes):
        for p, s in zip(prompts, successes):
            s = int(bool(s))
            if p == self.canonical:
                self.canon_n += 1
                self.canon_succ += s
            else:
                self.pool_n += 1
                self.pool_succ += s
                if p in self.pool_stats:
                    self.pool_stats[p][0] += 1
                    self.pool_stats[p][1] += s

    # ---- once per PPO iteration -----------------------------------------------------------
    @staticmethod
    def finish_iteration(mixers: list["PDEPromptMixer"]) -> dict:
        """Merge the canonical-prompt statistics of all stages, update the shared EMA / alpha
        (eq. 9-10) and reset the per-iteration counters. Returns a stats dict for logging."""
        if not mixers:
            return {}
        head = mixers[0]
        canon_n = sum(m.canon_n for m in mixers)
        canon_succ = sum(m.canon_succ for m in mixers)
        pool_n = sum(m.pool_n for m in mixers)
        pool_succ = sum(m.pool_succ for m in mixers)
        pool_stats = {p: [0, 0] for p in head.pool}
        for m in mixers:
            for p, (n, s) in m.pool_stats.items():
                pool_stats[p][0] += n
                pool_stats[p][1] += s
        alpha_prev = head.alpha
        if canon_n > 0:
            s_t = canon_succ / canon_n
            s_bar = head.beta * s_t + (1.0 - head.beta) * head.s_bar
        else:  # no canonical episode finished this iteration: keep the EMA
            s_t = float("nan")
            s_bar = head.s_bar
        alpha = float(np.clip(s_bar / head.c, head.alpha_min, 1.0))
        for m in mixers:
            m.s_bar = s_bar
            m.alpha = alpha
            m.iteration += 1
            m.reset_counts()
        return {
            "iteration": head.iteration,
            "alpha_used": alpha_prev,
            "alpha_next": alpha,
            "s_bar": s_bar,
            "canon_success": s_t,
            "canon_n": canon_n,
            "pool_success": (pool_succ / pool_n) if pool_n > 0 else float("nan"),
            "pool_n": pool_n,
            "pool_stats": {p: f"{s}/{n}" for p, (n, s) in pool_stats.items()},
        }
