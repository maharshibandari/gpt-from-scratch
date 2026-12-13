"""A deliberately naive implementation of causal attention, used only by the tests.

The real code in attention.py does everything with batched matrix multiplies. This
version loops over batch, head and query position in plain Python so that a reader
can check it line by line, and so the test suite has something independent to
compare against.
"""

from __future__ import annotations

import math

import numpy as np

Array = np.ndarray


def naive_single_head_attention(x: Array, wq: Array, wk: Array, wv: Array,
                                wo: Array, bq: Array, bk: Array, bv: Array,
                                bo: Array) -> Array:
    B, T, C = x.shape
    out = np.zeros_like(x)
    for b in range(B):
        q = x[b] @ wq + bq          # (T, C)
        k = x[b] @ wk + bk
        v = x[b] @ wv + bv
        mixed = np.zeros((T, C), dtype=x.dtype)
        for i in range(T):
            scores = np.array([float(q[i] @ k[j]) / math.sqrt(C) for j in range(T)])
            # causal: position i may only look at j <= i
            scores = np.array([scores[j] if j <= i else -np.inf for j in range(T)])
            m = scores.max()
            e = np.exp(scores - m)
            weights = e / e.sum()
            mixed[i] = sum(weights[j] * v[j] for j in range(T))
        out[b] = mixed @ wo + bo
    return out


def naive_multi_head_attention(x: Array, params: dict, n_head: int) -> Array:
    B, T, C = x.shape
    hs = C // n_head
    out = np.zeros_like(x)
    for b in range(B):
        q = x[b] @ params["wq"] + params["bq"]
        k = x[b] @ params["wk"] + params["bk"]
        v = x[b] @ params["wv"] + params["bv"]
        per_head = []
        for h in range(n_head):
            sl = slice(h * hs, (h + 1) * hs)
            qh, kh, vh = q[:, sl], k[:, sl], v[:, sl]
            mixed = np.zeros((T, hs), dtype=x.dtype)
            for i in range(T):
                scores = np.array([float(qh[i] @ kh[j]) / math.sqrt(hs) for j in range(T)])
                scores = np.array([scores[j] if j <= i else -np.inf for j in range(T)])
                m = scores.max()
                e = np.exp(scores - m)
                weights = e / e.sum()
                mixed[i] = sum(weights[j] * vh[j] for j in range(T))
            per_head.append(mixed)
        out[b] = np.concatenate(per_head, axis=-1) @ params["wo"] + params["bo"]
    return out
