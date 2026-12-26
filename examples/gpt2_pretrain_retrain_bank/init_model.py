"""Save a seeded random-init GPT-2 and its tokenizer as an HF model dir.

Usage:
    python examples/gpt2_pretrain_retrain_bank/init_model.py data/gpt2_pretrain/init

Every run of the bank starts from these weights, and the shard jobs pass this
dir as ``baseline_model``. ``save_models`` copies the tokenizer from ``model``,
so it is saved here too.
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel


def init_model(
    out: Path,
    tokenizer: str = "gpt2",
    seed: int = 0,
    n_layer: int = 12,
    n_embd: int = 768,
    n_head: int = 12,
    n_positions: int = 1024,
) -> None:
    """Write the config, weights and tokenizer of a fresh GPT-2 to ``out``."""
    tok = AutoTokenizer.from_pretrained(tokenizer)
    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=len(tok),
        n_layer=n_layer,
        n_embd=n_embd,
        n_head=n_head,
        n_positions=n_positions,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    GPT2LMHeadModel(config).save_pretrained(out)
    tok.save_pretrained(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-layer", type=int, default=12)
    ap.add_argument("--n-embd", type=int, default=768)
    ap.add_argument("--n-head", type=int, default=12)
    ap.add_argument("--n-positions", type=int, default=1024)
    args = ap.parse_args()
    init_model(
        args.out,
        args.tokenizer,
        args.seed,
        args.n_layer,
        args.n_embd,
        args.n_head,
        args.n_positions,
    )


if __name__ == "__main__":
    main()
