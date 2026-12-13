"""Gradient checks: the hand-written backward pass against finite differences."""
import numpy as np
import pytest

from gpt.layers import cross_entropy
from gpt.model import GPT, GPTConfig


@pytest.fixture
def tiny_model():
    rng = np.random.default_rng(0)
    config = GPTConfig(vocab_size=17, block_size=8, n_layer=1, n_head=2, n_embd=12)
    model = GPT(config, seed=3, dtype=np.float64)
    idx = rng.integers(0, 17, size=(4, 8))
    targets = rng.integers(0, 17, size=(4, 8))
    return model, idx, targets


def loss_of(model, idx, targets):
    logits, _ = model.forward(idx)
    loss, _ = cross_entropy(logits, targets)
    return loss


def test_backward_returns_a_gradient_for_every_parameter(tiny_model):
    model, idx, targets = tiny_model
    _, grads = model.loss_and_grads(idx, targets)
    assert set(grads) == set(model.params)
    for name, grad in grads.items():
        assert grad.shape == model.params[name].shape, name


def test_directional_gradient_check(tiny_model):
    """The whole gradient vector, projected onto random directions, against
    central differences. A wrong sign or a missing term anywhere moves the dot
    product far outside the tolerance."""
    model, idx, targets = tiny_model
    _, grads = model.loss_and_grads(idx, targets)
    rng = np.random.default_rng(7)
    step = 1e-6
    for _ in range(3):
        direction = {k: rng.normal(size=v.shape) for k, v in model.params.items()}
        analytic = sum(float((grads[k] * direction[k]).sum()) for k in grads)
        for k in model.params:
            model.params[k] += step * direction[k]
        plus = loss_of(model, idx, targets)
        for k in model.params:
            model.params[k] -= 2 * step * direction[k]
        minus = loss_of(model, idx, targets)
        for k in model.params:
            model.params[k] += step * direction[k]
        numeric = (plus - minus) / (2 * step)
        relative = abs(numeric - analytic) / max(1e-12, abs(numeric) + abs(analytic))
        assert relative < 1e-6, (numeric, analytic, relative)


def test_elementwise_gradient_check(tiny_model):
    """Spot-check individual entries with a magnitude worth measuring."""
    model, idx, targets = tiny_model
    _, grads = model.loss_and_grads(idx, targets)
    rng = np.random.default_rng(11)
    step = 1e-6
    checked = 0
    for name, param in model.params.items():
        flat = param.reshape(-1)
        for j in rng.choice(flat.size, size=min(4, flat.size), replace=False):
            original = flat[j]
            flat[j] = original + step
            plus = loss_of(model, idx, targets)
            flat[j] = original - step
            minus = loss_of(model, idx, targets)
            flat[j] = original
            numeric = (plus - minus) / (2 * step)
            analytic = grads[name].reshape(-1)[j]
            if abs(numeric) < 1e-5:
                continue          # below the noise floor of central differences
            checked += 1
            relative = abs(numeric - analytic) / (abs(numeric) + abs(analytic))
            assert relative < 1e-3, (name, j, numeric, analytic, relative)
    assert checked > 40


def test_gradient_check_catches_a_deliberate_bug(tiny_model):
    """A broken gradient must fail the same test the real one passes."""
    model, idx, targets = tiny_model
    _, grads = model.loss_and_grads(idx, targets)
    grads["head_w"] = grads["head_w"] * 1.01
    rng = np.random.default_rng(7)
    direction = {k: rng.normal(size=v.shape) for k, v in model.params.items()}
    analytic = sum(float((grads[k] * direction[k]).sum()) for k in grads)
    step = 1e-6
    for k in model.params:
        model.params[k] += step * direction[k]
    plus = loss_of(model, idx, targets)
    for k in model.params:
        model.params[k] -= 2 * step * direction[k]
    minus = loss_of(model, idx, targets)
    for k in model.params:
        model.params[k] += step * direction[k]
    numeric = (plus - minus) / (2 * step)
    relative = abs(numeric - analytic) / max(1e-12, abs(numeric) + abs(analytic))
    assert relative > 1e-6
