"""Build two disjoint query sets from the held-out FineWeb-Edu documents.

Usage:
    python examples/gpt2_pretrain_retrain_bank/build_queries.py \
        data/gpt2_pretrain --revision <commit sha> [--n 256]

Writes ``queries_a`` and ``queries_b``: each query is the first ``seq_len``
tokens of one held-out document with at least ``min_tokens`` tokens. Methods
are scored and ranked on set A; set B is a second draw from the same
distribution, evaluated on the same bank, to check that a ranking does not
depend on which queries were drawn. The queries are random documents rather
than hand-picked ones: in the GPT-2 WikiText bank 20 test queries behaved like
13 to 15 independent ones, so the count matters more than the selection, and
query_correlation.py reports the effective count of each set.
"""

import argparse
from collections.abc import Iterable
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer

from examples.gpt2_pretrain_retrain_bank.build_corpus import fineweb_docs


def query_rows(
    texts: Iterable[str], tokenizer, n: int, seq_len: int, min_tokens: int
) -> list[list[int]]:
    """The first ``seq_len`` tokens of the first ``n`` long enough texts."""
    rows = []
    for text in texts:
        ids = tokenizer(text)["input_ids"]
        if len(ids) >= min_tokens:
            rows.append(ids[:seq_len])
        if len(rows) == n:
            break
    if len(rows) < n:
        raise ValueError(f"only {len(rows)} of {n} queries found")
    return rows


def save_query_sets(rows: list[list[int]], out: Path) -> None:
    """Split ``rows`` in half and save the halves as queries_a and queries_b."""
    half = len(rows) // 2
    Dataset.from_dict({"input_ids": rows[:half]}).save_to_disk(str(out / "queries_a"))
    Dataset.from_dict({"input_ids": rows[half:]}).save_to_disk(str(out / "queries_b"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--revision", required=True, help="Commit sha of the dataset.")
    ap.add_argument("--n", type=int, default=256, help="Queries per set.")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--min-tokens", type=int, default=128)
    ap.add_argument("--tokenizer", default="gpt2")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    texts = fineweb_docs(args.revision, query=True)
    rows = query_rows(texts, tok, 2 * args.n, args.seq_len, args.min_tokens)
    save_query_sets(rows, args.out)


if __name__ == "__main__":
    main()
