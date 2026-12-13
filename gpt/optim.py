"""AdamW and a warmup + cosine learning-rate schedule, both written out."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

import numpy as np

Array = np.ndarray


def cosine_lr(step: int, base_lr: float, warmup_steps: int, total_steps: int,
              min_lr_ratio: float = 0.1) -> float:
    """Linear warmup to `base_lr`, then a cosine decay to base_lr * min_lr_ratio."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return base_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * factor)


class AdamW:
    """Adam with decoupled weight decay.

    m and v are the first and second moment estimates of the gradient. The step is
    m_hat / (sqrt(v_hat) + eps), where the hats are bias-corrected so that the very
    first steps are not tiny. Weight decay is applied straight to the weights
    instead of being folded into the gradient.
    """

    def __init__(self, params: Dict[str, Array], lr: float = 3e-3,
                 betas: Tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
                 weight_decay: float = 0.01, decay_min_ndim: int = 2) -> None:
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.decay_min_ndim = decay_min_ndim
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: Dict[str, Array]) -> None:
        self.t += 1
        lr_t = self.lr * math.sqrt(1 - self.b2**self.t) / (1 - self.b1**self.t)
        for k, p in self.params.items():
            g = grads[k]
            if p.ndim >= self.decay_min_ndim and self.weight_decay > 0:
                p -= self.lr * self.weight_decay * p
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            p -= lr_t * self.m[k] / (np.sqrt(self.v[k]) + self.eps)
