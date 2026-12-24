"""Tokenize FineWeb-Edu with the GPT-2 tokenizer and pack it into rows.

Usage:
    python examples/gpt2_pretrain_retrain_bank/build_corpus.py \
        data/gpt2_pretrain/train --revision <commit sha> [--tokens 2.5e9]

Documents are joined with an end-of-text token and cut into rows of
``seq_len`` tokens, saved with ``save_to_disk`` as one ``input_ids`` column.
A packed row is the unit the bank removes and the methods score. One document
in ``QUERY_EVERY`` (chosen by a hash of its id) is held out for the query sets
of build_queries.py and never enters the corpus. ``manifest.json`` records
the dataset, its revision and the row count, and ``row_sha256.txt`` one hash
per row, so a rebuilt corpus can be checked row by row.
"""

import argparse
import hashlib
import json
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Sequence, Value, load_dataset
from transformers import AutoTokenizer

DATASET = "HuggingFaceFW/fineweb-edu"
SUBSET = "sample-10BT"
QUERY_EVERY = 1000


def is_query_doc(doc_id: str) -> bool:
    """Whether a document is held out for the query sets."""
    digest = hashlib.sha256(doc_id.encode()).digest()
    return int.from_bytes(digest[:8], "little") % QUERY_EVERY == 0


def fineweb_docs(revision: str, query: bool) -> Iterator[str]:
    """Stream the text of FineWeb-Edu documents on one side of the hold-out."""
    ds = load_dataset(DATASET, SUBSET, split="train", streaming=True, revision=revision)
    for doc in ds:
        if is_query_doc(doc["id"]) == query:
            yield doc["text"]


def iter_rows(
    texts: Iterable[str], tokenizer, seq_len: int, max_rows: int
) -> Iterator[list[int]]:
    """Concatenate tokenized texts, each followed by EOS, into full rows."""
    buf: list[int] = []
    n = 0
    for text in texts:
        buf.extend(tokenizer(text)["input_ids"] + [tokenizer.eos_token_id])
        while len(buf) >= seq_len and n < max_rows:
            yield buf[:seq_len]
            buf = buf[seq_len:]
            n += 1
        if n >= max_rows:
            return


def pack_rows(
    texts: Iterable[str], tokenizer, seq_len: int, max_rows: int
) -> list[list[int]]:
    """All rows of ``iter_rows`` as a list, for small corpora."""
    return list(iter_rows(texts, tokenizer, seq_len, max_rows))


def save_corpus(rows: Iterable[list[int]], out: Path, manifest: dict) -> None:
    """Save the rows, the manifest and the per-row hashes to ``out``.

    The rows are streamed: each is hashed and written as it arrives, so the
    full corpus is never held in memory.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    hash_file = out.parent / f"{out.name}.row_sha256.part"
    count = 0

    def gen():
        nonlocal count
        with open(hash_file, "w") as f:
            for row in rows:
                ids = np.asarray(row, dtype=np.int32)
                f.write(hashlib.sha256(ids.tobytes()).hexdigest() + "\n")
                count += 1
                yield {"input_ids": ids}

    features = Features({"input_ids": Sequence(Value("int32"))})
    with tempfile.TemporaryDirectory(
        dir=out.parent, ignore_cleanup_errors=True
    ) as cache:
        # A fresh cache dir and fingerprint, so the generator always runs.
        ds = Dataset.from_generator(
            gen, features=features, cache_dir=cache, fingerprint=uuid.uuid4().hex
        )
        ds.save_to_disk(str(out))
        del ds
    hash_file.replace(out / "row_sha256.txt")
    (out / "manifest.json").write_text(json.dumps(manifest | {"rows": count}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--revision", required=True, help="Commit sha of the dataset.")
    ap.add_argument("--tokens", type=float, default=2.5e9)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--tokenizer", default="gpt2")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    max_rows = int(args.tokens) // args.seq_len
    rows = iter_rows(
        fineweb_docs(args.revision, query=False), tok, args.seq_len, max_rows
    )
    manifest = {
        "dataset": DATASET,
        "subset": SUBSET,
        "revision": args.revision,
        "tokenizer": args.tokenizer,
        "seq_len": args.seq_len,
        "query_every": QUERY_EVERY,
    }
    save_corpus(rows, args.out, manifest)


if __name__ == "__main__":
    main()
