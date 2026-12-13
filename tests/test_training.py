"""The model trains, the optimiser moves in the right direction, and runs repeat."""
import numpy as np

from gpt.layers import cross_entropy
from gpt.model import GPT, GPTConfig
from gpt.optim import AdamW, cosine_lr
from gpt.tokenizer import CharTokenizer
from gpt.train import get_batch


def test_loss_decreases_on_a_repeating_text():
    text = "the quick brown fox jumps over the lazy dog. " * 60
    tokenizer = CharTokenizer.from_text(text)
    ids = tokenizer.encode(text)
    config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=16, n_layer=1,
                       n_head=2, n_embd=32)
    model = GPT(config, seed=0)
    opt = AdamW(model.params, lr=3e-3)
    rng = np.random.default_rng(0)
    first = None
    for step in range(60):
        x, y = get_batch(ids, 8, 16, rng)
        loss, grads = model.loss_and_grads(x, y)
        opt.step(grads)
        if step == 0:
            first = loss
    assert first is not None
    assert loss < first * 0.6, (first, loss)
    assert loss < np.log(tokenizer.vocab_size)


def test_same_seed_gives_the_same_losses():
    text = "abcabcabcabcabcabcabcabcabcabc" * 4
    tokenizer = CharTokenizer.from_text(text)
    ids = tokenizer.encode(text)

    def run():
        config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=8, n_layer=1,
                           n_head=2, n_embd=16)
        model = GPT(config, seed=5)
        opt = AdamW(model.params, lr=3e-3)
        rng = np.random.default_rng(5)
        losses = []
        for _ in range(8):
            x, y = get_batch(ids, 4, 8, rng)
            loss, grads = model.loss_and_grads(x, y)
            opt.step(grads)
            losses.append(loss)
        return losses

    assert run() == run()


def test_cosine_schedule_warms_up_and_decays():
    assert cosine_lr(0, 1.0, warmup_steps=10, total_steps=100) < 0.11
    assert cosine_lr(9, 1.0, warmup_steps=10, total_steps=100) == 1.0
    assert cosine_lr(50, 1.0, warmup_steps=10, total_steps=100) < 0.65
    assert cosine_lr(100, 1.0, warmup_steps=10, total_steps=100) == 0.1


def test_adamw_minimises_a_quadratic():
    params = {"w": np.array([4.0, -3.0])}
    opt = AdamW(params, lr=0.1, weight_decay=0.0)
    for _ in range(200):
        opt.step({"w": 2 * params["w"]})       # gradient of ||w||^2
    assert np.all(np.abs(params["w"]) < 0.1)


def test_generation_shape_and_vocabulary():
    config = GPTConfig(vocab_size=11, block_size=8, n_layer=1, n_head=2, n_embd=8)
    model = GPT(config, seed=0)
    start = np.array([[1, 2, 3]])
    out = model.generate(start, max_new_tokens=5, temperature=1.0, rng=np.random.default_rng(0))
    assert out.shape == (1, 8)
    assert out[0, :3].tolist() == [1, 2, 3]
    assert out.min() >= 0 and out.max() < 11


def test_forward_rejects_a_sequence_longer_than_the_block():
    config = GPTConfig(vocab_size=5, block_size=4, n_layer=1, n_head=1, n_embd=4)
    model = GPT(config, seed=0)
    try:
        model.forward(np.zeros((1, 5), dtype=np.int64))
    except ValueError as exc:
        assert "block_size" in str(exc)
    else:
        raise AssertionError("expected a ValueError")
