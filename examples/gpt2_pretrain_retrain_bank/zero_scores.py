"""Write an all-zero score store with one row per training row.

Usage:
    python examples/gpt2_pretrain_retrain_bank/zero_scores.py \
        data/gpt2_pretrain/train data/gpt2_pretrain/zero_scores [--columns 1]

``bergson validate`` needs a score store before it builds a bank. The bank
itself does not depend on the scores, so the build uses zeros; the
correlations it prints for them are meaningless and its validation CSVs are
not used. Drop this once a bank can be built without scores (#553).
"""

import argparse
from pathlib import Path

import numpy as np
from datasets import load_from_disk

from bergson.score.score_writer import save_sequence_scores


def zero_scores(train: Path, out: Path, columns: int = 1) -> None:
    """Save ``len(train) x columns`` zeros as a bergson score store at ``out``."""
    n = len(load_from_disk(str(train)))
    save_sequence_scores(out, np.zeros((n, columns), dtype=np.float32))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--columns", type=int, default=1)
    args = ap.parse_args()
    zero_scores(args.train, args.out, args.columns)


if __name__ == "__main__":
    main()
