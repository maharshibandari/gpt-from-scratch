"""The model: token + position embeddings, N residual blocks, a final layer norm, a head.

Data flow and shapes (B batch, T context length, C width, V vocab):

    idx          (B, T)        int64 token ids
    wte[idx]     (B, T, C)     token embedding lookup
    + wpe[:T]    (T, C)        position embedding, broadcast over the batch
    N x block    (B, T, C)     attention then MLP, each wrapped in a residual add
    layer norm   (B, T, C)
    head         (B, T, V)     one score per vocabulary entry per position
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import numpy as np

from .attention import multi_head_attention_backward, multi_head_attention_forward
from .layers import (
    gelu,
    gelu_backward,
    layernorm_backward,
    layernorm_forward,
    softmax,
)

Array = np.ndarray

ATTN_KEYS = ("wq", "wk", "wv", "wo", "bq", "bk", "bv", "bo")


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64

    def to_dict(self) -> dict:
        return asdict(self)


def mlp_forward(x: Array, w1: Array, b1: Array, w2: Array, b2: Array):
    """Position-wise two-layer network: C -> 4C -> C, with GELU in between."""
    pre = x @ w1 + b1          # (B, T, 4C)
    hidden = gelu(pre)         # (B, T, 4C)
    out = hidden @ w2 + b2     # (B, T, C)
    return out, (x, pre, hidden, w1, w2)


def mlp_backward(dout: Array, cache) -> Tuple[Array, Dict[str, Array]]:
    x, pre, hidden, w1, w2 = cache
    C, four_c = w1.shape
    dh = dout @ w2.T                                      # (B, T, 4C)
    dpre = gelu_backward(dh, pre)                         # (B, T, 4C)
    dw2 = hidden.reshape(-1, four_c).T @ dout.reshape(-1, C)
    db2 = dout.reshape(-1, C).sum(axis=0)
    dw1 = x.reshape(-1, C).T @ dpre.reshape(-1, four_c)
    db1 = dpre.reshape(-1, four_c).sum(axis=0)
    dx = dpre @ w1.T
    return dx, {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2}


class GPT:
    """A decoder-only transformer with hand-written gradients.

    All parameters live in one flat dict of NumPy arrays so an optimiser can loop
    over `model.params.items()` without knowing anything about the architecture.
    """

    def __init__(self, config: GPTConfig, seed: int = 0, dtype=np.float32) -> None:
        if config.n_embd % config.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.config = config
        self.dtype = dtype
        rng = np.random.default_rng(seed)
        C, L = config.n_embd, config.n_layer
        std = 0.02
        # The output projection of each block and of the head is scaled down by
        # 1/sqrt(2*n_layer) so the residual stream does not grow with depth.
        proj_std = std / np.sqrt(2 * L)

        p: Dict[str, Array] = {
            "wte": rng.normal(0, std, (config.vocab_size, C)),
            "wpe": rng.normal(0, std, (config.block_size, C)),
        }
        for i in range(L):
            pre = f"h{i}."
            p[pre + "ln1_g"] = np.ones(C)
            p[pre + "ln1_b"] = np.zeros(C)
            p[pre + "ln2_g"] = np.ones(C)
            p[pre + "ln2_b"] = np.zeros(C)
            for k in ("wq", "wk", "wv", "wo"):
                p[pre + "attn." + k] = rng.normal(0, proj_std if k == "wo" else std, (C, C))
            for k in ("bq", "bk", "bv", "bo"):
                p[pre + "attn." + k] = np.zeros(C)
            p[pre + "mlp.w1"] = rng.normal(0, std, (C, 4 * C))
            p[pre + "mlp.b1"] = np.zeros(4 * C)
            p[pre + "mlp.w2"] = rng.normal(0, proj_std, (4 * C, C))
            p[pre + "mlp.b2"] = np.zeros(C)
        p["lnf_g"] = np.ones(C)
        p["lnf_b"] = np.zeros(C)
        p["head_w"] = rng.normal(0, std, (C, config.vocab_size))
        p["head_b"] = np.zeros(config.vocab_size)

        self.params: Dict[str, Array] = {k: v.astype(dtype) for k, v in p.items()}

    # ------------------------------------------------------------------ helpers
    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def _block_params(self, i: int) -> Dict[str, Array]:
        pre = f"h{i}."
        return {k: self.params[pre + "attn." + k] for k in ATTN_KEYS}

    # ------------------------------------------------------------------ forward
    def forward(self, idx: Array):
        cfg, p = self.config, self.params
        B, T = idx.shape
        if T > cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {cfg.block_size}")

        x = p["wte"][idx] + p["wpe"][:T][None, :, :]      # (B, T, C)
        blocks = []
        for i in range(cfg.n_layer):
            pre = f"h{i}."
            a, ln1_cache = layernorm_forward(x, p[pre + "ln1_g"], p[pre + "ln1_b"])
            attn_out, attn_cache = multi_head_attention_forward(
                a, self._block_params(i), cfg.n_head
            )
            x = x + attn_out                              # residual add
            m, ln2_cache = layernorm_forward(x, p[pre + "ln2_g"], p[pre + "ln2_b"])
            mlp_out, mlp_cache = mlp_forward(
                m, p[pre + "mlp.w1"], p[pre + "mlp.b1"], p[pre + "mlp.w2"], p[pre + "mlp.b2"]
            )
            x = x + mlp_out                               # residual add
            blocks.append((ln1_cache, attn_cache, ln2_cache, mlp_cache))

        xf, lnf_cache = layernorm_forward(x, p["lnf_g"], p["lnf_b"])
        logits = xf @ p["head_w"] + p["head_b"]           # (B, T, V)
        cache = {"idx": idx, "blocks": blocks, "lnf": lnf_cache, "xf": xf}
        return logits, cache

    # ----------------------------------------------------------------- backward
    def backward(self, dlogits: Array, cache) -> Dict[str, Array]:
        """Reverse-mode gradients for every parameter. Returns a dict of same shapes."""
        cfg, p = self.config, self.params
        B, T = cache["idx"].shape
        C = cfg.n_embd
        grads: Dict[str, Array] = {}

        xf = cache["xf"]
        grads["head_w"] = xf.reshape(-1, C).T @ dlogits.reshape(-1, cfg.vocab_size)
        grads["head_b"] = dlogits.reshape(-1, cfg.vocab_size).sum(axis=0)
        dx, g = layernorm_backward(dlogits @ p["head_w"].T, cache["lnf"])
        grads["lnf_g"], grads["lnf_b"] = g["gain"], g["bias"]

        for i in reversed(range(cfg.n_layer)):
            pre = f"h{i}."
            ln1_cache, attn_cache, ln2_cache, mlp_cache = cache["blocks"][i]

            dmlp_in, mlp_grads = mlp_backward(dx, mlp_cache)
            for k, v in mlp_grads.items():
                grads[pre + "mlp." + k] = v
            dln2_in, g2 = layernorm_backward(dmlp_in, ln2_cache)
            grads[pre + "ln2_g"], grads[pre + "ln2_b"] = g2["gain"], g2["bias"]
            dx = dx + dln2_in

            dattn_in, attn_grads = multi_head_attention_backward(dx, attn_cache)
            for k in ATTN_KEYS:
                grads[pre + "attn." + k] = attn_grads[k]
            dln1_in, g1 = layernorm_backward(dattn_in, ln1_cache)
            grads[pre + "ln1_g"], grads[pre + "ln1_b"] = g1["gain"], g1["bias"]
            dx = dx + dln1_in

        dwte = np.zeros_like(p["wte"])
        np.add.at(dwte, cache["idx"].reshape(-1), dx.reshape(-1, C))
        grads["wte"] = dwte
        dwpe = np.zeros_like(p["wpe"])
        dwpe[:T] = dx.sum(axis=0)
        grads["wpe"] = dwpe
        return grads

    def loss_and_grads(self, idx: Array, targets: Array):
        from .layers import cross_entropy

        logits, cache = self.forward(idx)
        loss, dlogits = cross_entropy(logits, targets)
        return loss, self.backward(dlogits, cache)

    # ---------------------------------------------------------------- inference
    def generate(
        self,
        idx: Array,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> Array:
        """Autoregressive sampling. idx is (B, T) and the result is (B, T + n)."""
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        rng = rng or np.random.default_rng(0)
        out = idx
        for _ in range(max_new_tokens):
            ctx = out[:, -self.config.block_size :]
            logits, _ = self.forward(ctx)
            last = logits[:, -1, :].astype(np.float64) / temperature   # (B, V)
            if top_k is not None:
                k = min(top_k, last.shape[-1])
                kth = np.sort(last, axis=-1)[:, -k][:, None]
                last = np.where(last < kth, -np.inf, last)
            probs = softmax(last, axis=-1)
            nxt = np.array(
                [rng.choice(probs.shape[-1], p=probs[b]) for b in range(probs.shape[0])],
                dtype=out.dtype,
            )[:, None]
            out = np.concatenate([out, nxt], axis=1)
        return out
