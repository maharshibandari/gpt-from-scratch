"""Causal self-attention, single head first and then multi-head.

Shapes used throughout:

    B  batch size (independent sequences trained in parallel)
    T  sequence length, in tokens, also called the context or block size
    C  embedding width (n_embd)
    H  number of attention heads
    hs head size, hs = C // H
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .layers import softmax

Array = np.ndarray

# A large negative number instead of -inf: exp(-1e30 - max) underflows to exactly
# 0.0 in float32 and float64, while -inf - (-inf) would produce nan.
_NEG = -1e30


def causal_mask(T: int) -> Array:
    """(T, T) boolean matrix, True where a position must NOT be attended to.

    Row i is the query position, column j the key position. A token may attend to
    itself and everything before it, so the future (j > i) is masked out.
    """
    return np.triu(np.ones((T, T), dtype=bool), k=1)


def single_head_attention_forward(x, wq, wk, wv, wo, bq, bk, bv, bo):
    """One attention head over the whole sequence.

    x  (B, T, C)
    wq, wk, wv, wo  (C, C)   bq, bk, bv, bo  (C,)
    returns out (B, T, C), cache
    """
    B, T, C = x.shape
    q = x @ wq + bq          # (B, T, C)  "what am I looking for"
    k = x @ wk + bk          # (B, T, C)  "what do I contain"
    v = x @ wv + bv          # (B, T, C)  "what do I hand over if picked"
    scale = 1.0 / np.sqrt(C)
    att = (q @ k.transpose(0, 2, 1)) * scale       # (B, T, T) query x key scores
    att = np.where(causal_mask(T), _NEG, att)      # (B, T, T) no peeking ahead
    probs = softmax(att, axis=-1)                  # (B, T, T) each row sums to 1
    mixed = probs @ v                              # (B, T, C) weighted sum of values
    out = mixed @ wo + bo                          # (B, T, C)
    cache = (x, q, k, v, probs, mixed, scale, wq, wk, wv, wo)
    return out, cache


def single_head_attention_backward(dout, cache) -> Tuple[Array, dict]:
    x, q, k, v, probs, mixed, scale, wq, wk, wv, wo = cache
    B, T, C = x.shape

    dmixed = dout @ wo.T                            # (B, T, C)
    dwo = mixed.reshape(-1, C).T @ dout.reshape(-1, C)
    dbo = dout.reshape(-1, C).sum(axis=0)

    dprobs = dmixed @ v.transpose(0, 2, 1)          # (B, T, T)
    dv = probs.transpose(0, 2, 1) @ dmixed          # (B, T, C)
    # softmax backward: datt = probs * (dprobs - sum_j dprobs*probs)
    datt = probs * (dprobs - (dprobs * probs).sum(axis=-1, keepdims=True))
    datt = datt * scale                             # (B, T, T)

    dq = datt @ k                                   # (B, T, C)
    dk = datt.transpose(0, 2, 1) @ q                # (B, T, C)

    xf = x.reshape(-1, C)
    dq_f, dk_f, dv_f = dq.reshape(-1, C), dk.reshape(-1, C), dv.reshape(-1, C)
    grads = {
        "wq": xf.T @ dq_f, "bq": dq_f.sum(axis=0),
        "wk": xf.T @ dk_f, "bk": dk_f.sum(axis=0),
        "wv": xf.T @ dv_f, "bv": dv_f.sum(axis=0),
        "wo": dwo, "bo": dbo,
    }
    dx = dq @ wq.T + dk @ wk.T + dv @ wv.T
    return dx, grads


def multi_head_attention_forward(x, params, n_head):
    """H heads computed in parallel, then concatenated and projected.

    params: wq, wk, wv, wo (C, C) and bq, bk, bv, bo (C,).
    Each head works on a slice of the channel axis of width hs = C // H.
    """
    B, T, C = x.shape
    if C % n_head:
        raise ValueError(f"n_embd {C} is not divisible by n_head {n_head}")
    hs = C // n_head
    wq, wk, wv, wo = params["wq"], params["wk"], params["wv"], params["wo"]
    bq, bk, bv, bo = params["bq"], params["bk"], params["bv"], params["bo"]

    q = x @ wq + bq                              # (B, T, C)
    k = x @ wk + bk
    v = x @ wv + bv

    def split(a):                                # (B, T, C) -> (B, H, T, hs)
        return a.reshape(B, T, n_head, hs).transpose(0, 2, 1, 3)

    qh, kh, vh = split(q), split(k), split(v)
    scale = 1.0 / np.sqrt(hs)
    att = (qh @ kh.transpose(0, 1, 3, 2)) * scale    # (B, H, T, T)
    att = np.where(causal_mask(T)[None, None], _NEG, att)
    probs = softmax(att, axis=-1)                    # (B, H, T, T)
    mixed = probs @ vh                               # (B, H, T, hs)
    joined = mixed.transpose(0, 2, 1, 3).reshape(B, T, C)   # (B, T, C)
    out = joined @ wo + bo                           # (B, T, C)
    cache = (x, q, k, v, probs, mixed, joined, scale, hs, n_head, params)
    return out, cache


def multi_head_attention_backward(dout, cache) -> Tuple[Array, dict]:
    x, q, k, v, probs, mixed, joined, scale, hs, n_head, params = cache
    B, T, C = x.shape

    djoined = dout @ params["wo"].T
    dwo = joined.reshape(-1, C).T @ dout.reshape(-1, C)
    dbo = dout.reshape(-1, C).sum(axis=0)

    dmixed = djoined.reshape(B, T, n_head, hs).transpose(0, 2, 1, 3)   # (B,H,T,hs)
    vh = v.reshape(B, T, n_head, hs).transpose(0, 2, 1, 3)
    dprobs = dmixed @ vh.transpose(0, 1, 3, 2)                          # (B,H,T,T)
    dvh = probs.transpose(0, 1, 3, 2) @ dmixed                          # (B,H,T,hs)
    datt = probs * (dprobs - (dprobs * probs).sum(axis=-1, keepdims=True))
    datt = datt * scale

    kh = k.reshape(B, T, n_head, hs).transpose(0, 2, 1, 3)
    qh = q.reshape(B, T, n_head, hs).transpose(0, 2, 1, 3)
    dqh = datt @ kh                                                     # (B,H,T,hs)
    dkh = datt.transpose(0, 1, 3, 2) @ qh

    def merge(a):     # (B, H, T, hs) -> (B, T, C)
        return a.transpose(0, 2, 1, 3).reshape(B, T, C)

    dq, dk, dv = merge(dqh), merge(dkh), merge(dvh)
    xf = x.reshape(-1, C)
    dq_f, dk_f, dv_f = dq.reshape(-1, C), dk.reshape(-1, C), dv.reshape(-1, C)
    grads = {
        "wq": xf.T @ dq_f, "bq": dq_f.sum(axis=0),
        "wk": xf.T @ dk_f, "bk": dk_f.sum(axis=0),
        "wv": xf.T @ dv_f, "bv": dv_f.sum(axis=0),
        "wo": dwo, "bo": dbo,
    }
    dx = (dq @ params["wq"].T + dk @ params["wk"].T + dv @ params["wv"].T)
    return dx, grads
