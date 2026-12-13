"""The four primitives the model is built from: softmax, GELU, layer norm, linear.

Every function here follows the same contract:

    forward(...)  -> (output, cache)
    backward(dout, cache) -> (dx, {param_name: dparam, ...})

`cache` is a tuple of the intermediate values the backward pass needs. Nothing is
computed twice, and nothing is stored that the backward pass does not read.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

Array = np.ndarray


def softmax(x: Array, axis: int = -1) -> Array:
    """Numerically stable softmax along `axis`.

    Subtract the per-row max before exponentiating: exp of a large positive number
    overflows float32, and the max is the largest value the row contains, so after
    subtraction every exponent is <= 0 and the result is unchanged mathematically.
    """
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def cross_entropy(logits: Array, targets: Array) -> Tuple[float, Array]:
    """Mean token-level cross entropy.

    logits  (B, T, V)  raw scores for each of V tokens at each of T positions
    targets (B, T)     the correct token id at each position

    Returns (loss, dlogits) where dlogits has the same shape as logits.
    """
    B, T, V = logits.shape
    flat = logits.reshape(B * T, V)
    probs = softmax(flat, axis=-1)
    rows = np.arange(B * T)
    correct = probs[rows, targets.reshape(-1)]
    loss = float(-np.log(correct + 1e-12).mean())
    dflat = probs
    dflat[rows, targets.reshape(-1)] -= 1.0
    dflat /= B * T
    return loss, dflat.reshape(B, T, V)


def gelu(x: Array) -> Array:
    """GELU, tanh approximation (the one GPT-2 uses)."""
    return 0.5 * x * (1.0 + np.tanh(_GELU_C * (x + 0.044715 * x**3)))


_GELU_C = float(np.sqrt(2.0 / np.pi))


def gelu_backward(dout: Array, x: Array) -> Array:
    inner = _GELU_C * (x + 0.044715 * x**3)
    t = np.tanh(inner)
    dinner = _GELU_C * (1.0 + 3.0 * 0.044715 * x**2)
    return dout * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * dinner)


def layernorm_forward(x: Array, gain: Array, bias: Array, eps: float = 1e-5):
    """Normalise the last axis to zero mean / unit variance, then scale and shift.

    x (..., C) -> out (..., C). Shapes never change; the statistics are taken over
    the channel axis for every position independently.
    """
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv_std
    out = gain * xhat + bias
    return out, (xhat, inv_std, gain)


def layernorm_backward(dout: Array, cache) -> Tuple[Array, Dict[str, Array]]:
    xhat, inv_std, gain = cache
    C = xhat.shape[-1]
    flat = lambda a: a.reshape(-1, C)
    dgain = (flat(dout) * flat(xhat)).sum(axis=0)
    dbias = flat(dout).sum(axis=0)
    dxhat = dout * gain
    dx = inv_std * (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    return dx, {"gain": dgain, "bias": dbias}


def linear_forward(x: Array, w: Array, b: Array):
    """x (..., nin) @ w (nin, nout) + b -> (..., nout)."""
    return x @ w + b, (x, w)


def linear_backward(dout: Array, cache) -> Tuple[Array, Dict[str, Array]]:
    x, w = cache
    nin, nout = w.shape
    dx = dout @ w.T
    dw = x.reshape(-1, nin).T @ dout.reshape(-1, nout)
    db = dout.reshape(-1, nout).sum(axis=0)
    return dx, {"w": dw, "b": db}
