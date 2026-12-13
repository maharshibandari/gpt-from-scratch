# gpt-from-scratch

A small GPT written out in plain Python and NumPy. No PyTorch, no autograd, no
`loss.backward()`. Every forward pass and every gradient is a function you can read
top to bottom, and the tests check the gradients against finite differences.

It trains on CPU in about eight minutes and produces text that is recognisably
Shakespeare-shaped. It is not a good language model. It is a model you can learn
from, and that is the whole point.

[![CI](https://github.com/maharshibandari/gpt-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/maharshibandari/gpt-from-scratch/actions/workflows/ci.yml)

## Results

Trained on the 1.1 MB tiny Shakespeare file shipped in `data/`, character level,
65-token vocabulary, one CPU core.

| Metric | Value |
| --- | --- |
| Final train loss | **1.7090** |
| Final validation loss | **1.8459** |
| Loss at step 0 (untrained) | 4.1851 train / 4.1836 val |
| Random baseline (ln 65) | 4.1744 |
| Parameters | 354,401 |
| Steps, batch, context | 1500 steps x 16 sequences x 64 tokens |
| Tokens seen | 1,536,000 (about 1.5 passes over the training split) |
| Training time | 462 s on one CPU core |
| Model | 3 layers, 4 heads, width 96 |

Every number above is printed by the training command below, and the curve is drawn
from the `metrics.json` that run writes.

![loss curve](docs/loss_curve.png)

Validation loss ends 0.14 above train loss. That gap is real: the
model has 354,401 parameters and sees the training text about
1.5 times, so it starts memorising. There is no
dropout here, which is one reason. It is not a bug in the training loop, and it is not
hidden.

### Generated samples

Same prompt (a newline), same temperature 0.8, top-k 40, same seed. The checkpoint at
step 250, then the final checkpoint at step 1500.

**Step 250** (train loss 2.3225, val 2.3317)

```
PE:
Sorenth tas thea.
I reyourd bre myor!

CKINL:
Ser hange ke onof, blshor syorch thist stratut wnor tollde thas
Tho t hethe thalld olis weche lo thl ide stho indse hour yo.

Haver are ithe ne yo treake ort mod as ithous acor,
Qend teler yowing:
Wat hyor tenou t, llan
Thaseth yorer theph ie mel wis
```

**Step 1500** (train loss 1.7090, val 1.8459)

```
No God thy Frather lady!

Your have my is of the to the lord,
And by bover mutter on thurry.

VOLURENCESTIO:
So say, I be will deathat lord prof's thiir shee the lust
do hurds, wound that of ourse true sheem much
lant usse as not the be thy worther they live.

For Mear to sturnts, whore of I have st
```

At step 250 the model has learned the shape of a script: speaker names in capitals, a
colon, line breaks. The words are noise. At step 1500 the words are still
invented, but the rhythm, the punctuation and the alternation between speaker names
and verse are right. That gap between structure and vocabulary is what a character
model learns first and last.

## Run it

```
git clone <this repo> && cd gpt-from-scratch
pip install -e ".[dev]"
python -m pytest -q                       # 25 tests, about 2 seconds
python -m gpt.train --out runs/main       # 1500 steps, about 8 minutes on one core
python -m gpt.plot --metrics runs/main/metrics.json --out docs/loss_curve.png
python -m gpt.generate --checkpoint runs/main/ckpt_step1500.npz --tokens 400
```

Nothing needs a network connection, a GPU or an API key. NumPy is the only runtime
dependency. Training is deterministic: the same seed gives the same losses on the same
machine, and `tests/test_training.py` asserts it.

The exact command behind the table above:

```
python -m gpt.train --out runs/main --steps 1500 --batch-size 16 --block-size 64 \
  --n-layer 3 --n-head 4 --n-embd 96 --lr 3e-3 --warmup 100 --eval-interval 100 \
  --eval-batches 15 --sample-steps 250,1500 --sample-tokens 300 --temperature 0.8 --top-k 40
```

`--resume runs/main` continues an interrupted run exactly: the RNG state and the Adam
moments are saved next to the weights.

## The maths, in order

Notation: `B` batch size (16), `T` context length (64), `C` width (96), `V` vocabulary
(65), `H` heads (4), `hs = C / H = 24` the width of one head, `4C = 384` the hidden
width inside a block.

### 1. Tokens

The tokeniser is a sorted list of the 65 distinct characters in the corpus. Encoding
is a dictionary lookup, so `"hello"` becomes an `int64` array of shape `(5,)`. A batch
is `x` of shape `(B, T)` and targets `y` of the same shape, where `y` is `x` shifted
one position left: at every position the model is asked for the *next* character, so
`y[b, t] = x[b, t+1]`.

### 2. Embeddings

Two lookup tables. `wte` has shape `(V, C)`, one row per character. `wpe` has shape
`(T, C)`, one row per position.

```
x = wte[idx] + wpe[:T]        (B, T) -> (B, T, C), plus (T, C) broadcast -> (B, T, C)
```

Positions matter because attention itself has no notion of order: it is a weighted
average over a set. The position embedding is the only thing that tells the model that
the third token is the third token.

### 3. Layer norm

For each position independently, take the `C` numbers in that vector, subtract their
mean, divide by their standard deviation, then scale by a learned `gain` and add a
learned `bias`, both of shape `(C,)`.

```
mu    = mean(x, axis=-1)                     (B, T, 1)
var   = var(x, axis=-1)                      (B, T, 1)
xhat  = (x - mu) / sqrt(var + 1e-5)          (B, T, C)
out   = gain * xhat + bias                   (B, T, C)
```

Why: it keeps the scale of activations stable through many layers, so one learning
rate works for all of them. The backward pass is the messy one, because every input
element affects the output through the mean and the variance as well as through
itself:

```
dx = inv_std * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))
```

with both means over the channel axis. `gpt/layers.py` has it with comments.

### 4. Single-head causal self-attention

Each token builds three vectors by multiplying its own `C` numbers by three learned
`(C, C)` matrices:

- **query** `q = x @ Wq + bq` - what this position is looking for
- **key** `k = x @ Wk + bk` - what this position contains, for others to match
- **value** `v = x @ Wv + bv` - what this position hands over if it is picked

Every position scores itself against every other position with a dot product:

```
scores = q @ k.T / sqrt(C)        (B, T, C) x (B, C, T) -> (B, T, T)
```

The `1/sqrt(C)` stops the scores growing with width, which would saturate the softmax.
Causal masking sets every entry above the diagonal to a large negative number, so
position `t` can only attend to positions `0..t`. Without the mask the model could read
the answer it is being trained to predict.

`softmax` along the last axis turns each row of `(T, T)` scores into `T` weights that
sum to 1. The output is the weighted average of the value vectors:

```
probs = softmax(masked_scores)    (B, T, T)
mixed = probs @ v                 (B, T, T) x (B, T, C) -> (B, T, C)
out   = mixed @ Wo + bo           (B, T, C)
```

Backward, in the same order:

```
dmixed  = dout @ Wo.T                    (B, T, C)
dprobs  = dmixed @ v.T                   (B, T, T)
dv      = probs.T @ dmixed               (B, T, C)
dscores = probs * (dprobs - sum(dprobs * probs, -1, keepdims)) * scale
dq      = dscores @ k                    (B, T, C)
dk      = dscores.T @ q                  (B, T, C)
dx      = dq @ Wq.T + dk @ Wk.T + dv @ Wv.T
```

The `probs * (dprobs - sum(...))` line is the softmax derivative: it comes from the
fact that increasing one score takes weight away from the others.

### 5. Multi-head

One head can only express one kind of relationship. With `H` heads the width `C` is
split into `H` slices of `hs = 24` channels, each slice runs its own attention with its
own weights, and the results are concatenated back to `C` and mixed by `Wo`:

```
(B, T, C) -> (B, T, H, hs) -> (B, H, T, hs)     # head axis moved forward
scores: (B, H, T, hs) x (B, H, hs, T) -> (B, H, T, T)
out:    (B, H, T, hs) -> (B, T, H, hs) -> (B, T, C)
```

`tests/test_attention.py` checks that the batched version agrees with a naive
triple-loop implementation to 1e-10, and that one head reduces to the single-head code.

### 6. The MLP

After attention mixes information between positions, a small network thinks about each
position on its own:

```
h   = gelu(x @ W1 + b1)     (B, T, C) -> (B, T, 4C)
out = h @ W2 + b2           (B, T, 4C) -> (B, T, C)
```

GELU is a smooth version of ReLU. Its derivative is written out in `gpt/layers.py`;
both are used in the backward pass.

### 7. Residual blocks and pre-norm

A block is

```
x = x + attention(layer_norm(x))
x = x + mlp(layer_norm(x))
```

The `x +` is a residual connection: gradients flow straight back along it, which is
what makes deep stacks trainable. Normalising *before* the sublayer (pre-norm) rather
than after keeps that path clean. Shapes never change inside a block: `(B, T, C)` in,
`(B, T, C)` out, 3 times.

### 8. The head and the loss

A final layer norm, then one `(C, V)` matrix turns each position's `C` numbers into
`V` scores:

```
logits = layer_norm(x) @ W_head + b_head      (B, T, C) -> (B, T, V)
```

Cross entropy compares those scores with the true next character: softmax to
probabilities, take the log probability of the correct character, average over all
`B*T` positions.

```
loss = -mean(log softmax(logits)[target])
```

The gradient with respect to the logits is the short expression

```
dlogits = (softmax(logits) - onehot(target)) / (B*T)
```

which is what `cross_entropy` in `gpt/layers.py` returns alongside the loss.

### 9. Backward

`GPT.backward` walks the graph in reverse: head, final layer norm, then each block from
last to first, undoing the MLP, its layer norm, the attention, its layer norm, and
finally scattering gradients back into the embedding tables with `np.add.at` (every
token id that appeared gets the sum of the gradients of all its occurrences).

Each `forward` returns a cache of exactly the values its `backward` needs. That is the
whole trick to hand-written backprop: decide what the backward pass will need, keep
that, and check the result numerically. `tests/test_gradients.py` projects the full
gradient vector onto random directions and compares it with central differences; it
also contains a test that a deliberately wrong gradient fails the same check.

### 10. AdamW and the schedule

Adam keeps a running average of the gradient (`m`) and of the squared gradient (`v`)
for every parameter, and divides one by the square root of the other, so each
parameter gets its own effective step size. Both averages are bias-corrected at the
start, when they are still mostly zeros. Weight decay is applied straight to the
weights (decoupled), which is what makes it Adam**W**.

The learning rate warms up linearly over the first 100 steps, then follows a cosine
down to 10% of its peak. Warmup stops a large first step destroying random initial
weights; the decay lets the model settle.

### 11. Sampling

Generation is the training forward pass in a loop: take the last position's logits,
divide by temperature, optionally keep only the top-k scores, softmax, draw one token,
append it, repeat. The context is cropped to the last `T` tokens each time. This is the
slow way to sample (it recomputes the whole prefix every step); a KV cache would make
it much faster, and it is not here.

## What is deliberately missing

- **No dropout.** The validation gap above is partly because of that.
- **No KV cache.** Sampling is quadratic in the number of new tokens.
- **No mixed precision, no fused kernels.** This is the reference, not the fast path.
- **No subword tokeniser.** Character level only, so the vocabulary is tiny and
  sequences are long.
- **One dataset, one size.** 354,401 parameters is small on purpose.
- **Float32 on one core.** Rerunning on a different BLAS may change the last two digits
  of the losses.

## Tests

```
python -m pytest -q
```

| File | What it proves |
| --- | --- |
| `tests/test_tokenizer.py` | encode/decode round trip, stable ids, unknown characters rejected, save and load |
| `tests/test_attention.py` | attention matches a naive loop implementation to 1e-10, one head equals single-head, a token cannot see the future |
| `tests/test_gradients.py` | the hand-written backward pass matches finite differences, and a deliberately broken gradient fails the check |
| `tests/test_training.py` | loss falls on a repeating text, the same seed gives the same losses, the schedule warms up and decays, AdamW minimises a quadratic, generation respects the vocabulary and the context limit |

CI runs the suite on Python 3.10 and 3.12, then trains for 20 steps and draws a curve,
so a broken training loop cannot pass.

## Layout

```
gpt/tokenizer.py   character vocabulary
gpt/layers.py      softmax, GELU, layer norm, linear, cross entropy (forward + backward)
gpt/attention.py   single-head and multi-head causal self-attention
gpt/model.py       embeddings, blocks, head, full forward and backward
gpt/optim.py       AdamW and the warmup + cosine schedule
gpt/train.py       training loop, evaluation, checkpointing, resume
gpt/generate.py    sample from a checkpoint
gpt/plot.py        draw the loss curve as a PNG with the standard library
gpt/reference.py   the naive attention used only by the tests
runs/main/         the committed run: metrics, samples, checkpoints
```

## Data

`data/tinyshakespeare.txt` is the tiny Shakespeare corpus: 1,115,394 characters of
Shakespeare's plays, public domain, speaker names kept. It is the file many
character-model tutorials use because it is small enough to train on and rich enough to
show structure.

## Licence

MIT. See `LICENSE`.
