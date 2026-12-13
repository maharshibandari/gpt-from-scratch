"""Train the model on a text file. CPU only, no dependencies beyond NumPy.

    python -m gpt.train --steps 1200 --out runs/main

Writes into --out:
    model.npz           final weights
    ckpt_step<N>.npz    weights at each checkpoint where samples were drawn
    metrics.json        train/val loss at every eval step, plus lr and wall time
    samples.json        generated text at each checkpoint
    final.json          the headline numbers (also printed to stdout)
    tokenizer.json      the character vocabulary
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .layers import cross_entropy
from .model import GPT, GPTConfig
from .optim import AdamW, cosine_lr
from .tokenizer import CharTokenizer, train_val_split


def get_batch(data: np.ndarray, batch_size: int, block_size: int,
              rng: np.random.Generator):
    """Sample `batch_size` random contiguous windows and the token after each."""
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i : i + block_size] for i in ix])            # (B, T)
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix])    # (B, T)
    return x, y


def evaluate(model: GPT, data: np.ndarray, batch_size: int, block_size: int,
             n_batches: int, seed: int = 1234) -> float:
    """Mean cross entropy over a fixed set of windows, so numbers are comparable."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(n_batches):
        x, y = get_batch(data, batch_size, block_size, rng)
        logits, _ = model.forward(x)
        loss, _ = cross_entropy(logits, y)
        total += loss
    return total / n_batches


def load_checkpoint(path: str, config: GPTConfig) -> GPT:
    model = GPT(config, seed=0)
    with np.load(path) as data:
        for k in model.params:
            model.params[k] = data[k].astype(model.dtype)
    return model


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/tinyshakespeare.txt")
    p.add_argument("--out", default="runs/main")
    p.add_argument("--steps", type=int, default=1500,
                   help="total training steps; the LR schedule is planned over this horizon")
    p.add_argument("--stop-at", type=int, default=None,
                   help="stop early at this step (for resuming a long run in pieces)")
    p.add_argument("--resume", default=None, metavar="DIR",
                   help="continue from the state saved in DIR (exactly, including RNG and Adam moments)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--n-layer", type=int, default=2)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--sample-steps", default="250,1500",
                   help="comma separated steps at which to draw samples and save a checkpoint")
    p.add_argument("--sample-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--quiet", action="store_true")
    return p


def save_state(out_dir: str, model: GPT, opt: AdamW, rng: np.random.Generator,
               records: list, samples: list) -> None:
    """Persist everything needed to continue this run bit-for-bit."""
    np.savez(os.path.join(out_dir, "model.npz"), **model.params)
    np.savez(os.path.join(out_dir, "optim.npz"), t=np.array(opt.t), **{
        "m_" + k: v for k, v in opt.m.items()
    }, **{"v_" + k: v for k, v in opt.v.items()})
    with open(os.path.join(out_dir, "rng.json"), "w", encoding="utf-8") as fh:
        json.dump({"generator": rng.bit_generator.state}, fh)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"config": model.config.to_dict(), "records": records}, fh, indent=2)
    with open(os.path.join(out_dir, "samples.json"), "w", encoding="utf-8") as fh:
        json.dump(samples, fh, indent=2)


def load_state(out_dir: str, model: GPT, opt: AdamW, rng: np.random.Generator):
    with np.load(os.path.join(out_dir, "model.npz")) as data:
        for k in model.params:
            model.params[k] = data[k].astype(model.dtype)
    with np.load(os.path.join(out_dir, "optim.npz")) as data:
        opt.t = int(data["t"])
        for k in model.params:
            opt.m[k] = data["m_" + k].astype(model.dtype)
            opt.v[k] = data["v_" + k].astype(model.dtype)
    with open(os.path.join(out_dir, "rng.json"), "r", encoding="utf-8") as fh:
        rng.bit_generator.state = json.load(fh)["generator"]
    with open(os.path.join(out_dir, "metrics.json"), "r", encoding="utf-8") as fh:
        records = json.load(fh)["records"]
    with open(os.path.join(out_dir, "samples.json"), "r", encoding="utf-8") as fh:
        samples = json.load(fh)
    return records, samples


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    stop_at = args.stop_at or args.steps
    if stop_at > args.steps:
        raise SystemExit("--stop-at cannot exceed --steps")
    sample_steps = sorted({int(s) for s in str(args.sample_steps).split(",") if s.strip()})
    sample_steps = [s for s in sample_steps if 0 < s <= args.steps]

    text = open(args.data, "r", encoding="utf-8").read()
    tokenizer = CharTokenizer.from_text(text)
    ids = tokenizer.encode(text)
    train_ids, val_ids = train_val_split(ids, 0.1)

    config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size,
                       n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(config, seed=args.seed)
    opt = AdamW(model.params, lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed + 1)
    tokenizer.save(os.path.join(args.out, "tokenizer.json"))

    if args.resume:
        records, samples = load_state(args.resume, model, opt, rng)
        start_step = records[-1]["step"]
        if not args.quiet:
            print(f"resumed at step {start_step}")
    else:
        records, samples = [], []
        start_step = 0
        start_loss = evaluate(model, train_ids, args.batch_size, args.block_size, args.eval_batches)
        start_val = evaluate(model, val_ids, args.batch_size, args.block_size, args.eval_batches)
        records.append({"step": 0, "train_loss": start_loss, "val_loss": start_val, "lr": 0.0,
                        "elapsed_s": 0.0})
        if not args.quiet:
            print(f"step 0  train {start_loss:.4f}  val {start_val:.4f}  (random baseline "
                  f"{np.log(tokenizer.vocab_size):.4f})")

    # Keep the clock cumulative across a resumed run so the log reads as one run.
    t0 = time.time() - (records[-1]["elapsed_s"] if records else 0.0)
    tokens_seen = 0
    for step in range(start_step + 1, stop_at + 1):
        lr = cosine_lr(step - 1, args.lr, args.warmup, args.steps, args.min_lr_ratio)
        opt.lr = lr
        x, y = get_batch(train_ids, args.batch_size, args.block_size, rng)
        loss, grads = model.loss_and_grads(x, y)
        opt.step(grads)
        tokens_seen += x.size

        if step in sample_steps:
            np.savez(os.path.join(args.out, f"ckpt_step{step}.npz"), **model.params)
            seed_ids = tokenizer.encode("\n")[None, :]
            out = model.generate(seed_ids, args.sample_tokens, args.temperature,
                                 args.top_k, np.random.default_rng(0))
            samples.append({"step": step, "text": tokenizer.decode(out[0])})
            if not args.quiet:
                print(f"--- sample at step {step} ---")
                print(samples[-1]["text"][:400])

        if step % args.eval_interval == 0 or step == args.steps:
            train_loss = evaluate(model, train_ids, args.batch_size, args.block_size,
                                  args.eval_batches)
            val_loss = evaluate(model, val_ids, args.batch_size, args.block_size,
                                args.eval_batches)
            records.append({"step": step, "train_loss": train_loss, "val_loss": val_loss,
                            "lr": lr, "elapsed_s": round(time.time() - t0, 2)})
            if not args.quiet:
                print(f"step {step}  train {train_loss:.4f}  val {val_loss:.4f}  lr {lr:.2e}")
            save_state(args.out, model, opt, rng, records, samples)

    wall = time.time() - t0
    if stop_at < args.steps:
        save_state(args.out, model, opt, rng, records, samples)
        return {"stopped_at": stop_at, "steps": args.steps}

    save_state(args.out, model, opt, rng, records, samples)
    final = {
        "config": config.to_dict(),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "tokens_seen": int(records[-1]["step"] * args.batch_size * args.block_size),
        "params": model.num_params(),
        "wall_seconds": round(wall, 1),
        "random_baseline_loss": float(np.log(tokenizer.vocab_size)),
        "initial_train_loss": records[0]["train_loss"],
        "initial_val_loss": records[0]["val_loss"],
        "final_train_loss": records[-1]["train_loss"],
        "final_val_loss": records[-1]["val_loss"],
        "vocab_size": tokenizer.vocab_size,
        "train_chars": int(len(train_ids)),
        "val_chars": int(len(val_ids)),
    }
    with open(os.path.join(args.out, "final.json"), "w", encoding="utf-8") as fh:
        json.dump(final, fh, indent=2)

    if not args.quiet:
        print("\n=== summary ===")
        print(json.dumps(final, indent=2))
    return final


if __name__ == "__main__":
    main()
