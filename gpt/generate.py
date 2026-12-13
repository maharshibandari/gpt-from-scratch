"""Sample text from a trained checkpoint.

    python -m gpt.generate --checkpoint runs/main/ckpt_step1500.npz --tokens 400
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .model import GPT, GPTConfig
from .tokenizer import CharTokenizer


def load_checkpoint(path: str, tokenizer: CharTokenizer, config: GPTConfig) -> GPT:
    model = GPT(config, seed=0)
    with np.load(path) as data:
        for name in model.params:
            model.params[name] = data[name].astype(model.dtype)
    return model


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Sample from a checkpoint")
    parser.add_argument("--checkpoint", default="runs/main/ckpt_step1500.npz")
    parser.add_argument("--tokenizer", default="runs/main/tokenizer.json")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    with open(args.tokenizer, "r", encoding="utf-8") as fh:
        tokenizer = CharTokenizer.from_dict(json.load(fh))
    config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=64, n_layer=3,
                       n_head=4, n_embd=96)
    model = load_checkpoint(args.checkpoint, tokenizer, config)
    ids = tokenizer.encode(args.prompt)[None, :]
    out = model.generate(ids, args.tokens, args.temperature, args.top_k,
                         np.random.default_rng(args.seed))
    print(tokenizer.decode(out[0]))


if __name__ == "__main__":
    main()
