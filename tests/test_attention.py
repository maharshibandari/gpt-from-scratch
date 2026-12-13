"""Attention is checked against a naive reference implementation, line by line."""
import numpy as np
import pytest

from gpt.attention import (
    causal_mask,
    multi_head_attention_forward,
    single_head_attention_forward,
)
from gpt.reference import naive_multi_head_attention, naive_single_head_attention


def make_params(rng, C, n_head):
    scale = 0.5
    return {
        "wq": rng.normal(0, scale, (C, C)), "bq": rng.normal(0, 0.1, C),
        "wk": rng.normal(0, scale, (C, C)), "bk": rng.normal(0, 0.1, C),
        "wv": rng.normal(0, scale, (C, C)), "bv": rng.normal(0, 0.1, C),
        "wo": rng.normal(0, scale, (C, C)), "bo": rng.normal(0, 0.1, C),
    }


def test_causal_mask_is_upper_triangular():
    mask = causal_mask(4)
    assert mask.shape == (4, 4)
    assert not mask[0, 0] and mask[0, 1]
    assert not mask[3, 3]
    assert mask.sum() == 6


@pytest.mark.parametrize("B,T,C", [(1, 1, 4), (2, 5, 8), (3, 7, 6)])
def test_single_head_matches_naive_reference(B, T, C):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(B, T, C))
    p = make_params(rng, C, 1)
    fast, _ = single_head_attention_forward(
        x, p["wq"], p["wk"], p["wv"], p["wo"], p["bq"], p["bk"], p["bv"], p["bo"]
    )
    slow = naive_single_head_attention(
        x, p["wq"], p["wk"], p["wv"], p["wo"], p["bq"], p["bk"], p["bv"], p["bo"]
    )
    np.testing.assert_allclose(fast, slow, atol=1e-10)


@pytest.mark.parametrize("n_head", [1, 2, 4])
def test_multi_head_matches_naive_reference(n_head):
    rng = np.random.default_rng(1)
    B, T, C = 2, 6, 8
    x = rng.normal(size=(B, T, C))
    params = make_params(rng, C, n_head)
    fast, _ = multi_head_attention_forward(x, params, n_head)
    slow = naive_multi_head_attention(x, params, n_head)
    np.testing.assert_allclose(fast, slow, atol=1e-10)


def test_one_head_multi_head_equals_single_head():
    rng = np.random.default_rng(2)
    B, T, C = 2, 5, 8
    x = rng.normal(size=(B, T, C))
    p = make_params(rng, C, 1)
    multi, _ = multi_head_attention_forward(x, p, 1)
    single, _ = single_head_attention_forward(
        x, p["wq"], p["wk"], p["wv"], p["wo"], p["bq"], p["bk"], p["bv"], p["bo"]
    )
    np.testing.assert_allclose(multi, single, atol=1e-12)


def test_a_token_cannot_see_the_future():
    """Changing the last token must not change the output at earlier positions."""
    rng = np.random.default_rng(3)
    B, T, C = 1, 6, 8
    x = rng.normal(size=(B, T, C))
    p = make_params(rng, C, 2)
    before, _ = multi_head_attention_forward(x, p, 2)
    x2 = x.copy()
    x2[:, -1, :] += 10.0
    after, _ = multi_head_attention_forward(x2, p, 2)
    np.testing.assert_allclose(before[:, :-1], after[:, :-1], atol=1e-12)
    assert not np.allclose(before[:, -1], after[:, -1])
