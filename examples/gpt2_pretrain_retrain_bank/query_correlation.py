"""How many independent queries a query set is worth on a bank.

Usage:
    python examples/gpt2_pretrain_retrain_bank/query_correlation.py \
        runs/gpt2_pretrain/eval/trackstar_a/validation.csv [--shuffles 100]

From the measured loss changes in a validation.csv (one row per subset and
query), the correlation matrix C of the queries over the subsets gives the
effective number of queries (tr C)^2 / tr(C^2): the query count if the
queries vary independently, 1 if they all move together. With few subsets C
is noisy and the number sits below the query count even for independent
queries, so it is printed next to the same number after shuffling each query's
column on its own, which removes any real correlation.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def effective_queries(diffs: np.ndarray) -> float:
    """(tr C)^2 / tr(C^2) for the query-by-query correlation C of ``diffs``."""
    c = np.corrcoef(diffs, rowvar=False)
    return float(np.trace(c) ** 2 / np.trace(c @ c))


def shuffled_effective_queries(diffs: np.ndarray, shuffles: int, seed: int) -> float:
    """Mean effective count after permuting each column independently."""
    rng = np.random.default_rng(seed)
    counts = [
        effective_queries(np.stack([rng.permutation(col) for col in diffs.T], axis=1))
        for _ in range(shuffles)
    ]
    return float(np.mean(counts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("validation", type=Path)
    ap.add_argument("--shuffles", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    val = pd.read_csv(args.validation)
    diffs = val.pivot(index="subset", columns="query", values="diff").to_numpy()
    n_sub, n_q = diffs.shape
    eff = effective_queries(diffs)
    ceiling = shuffled_effective_queries(diffs, args.shuffles, args.seed)
    print(
        f"{n_q} queries over {n_sub} subsets: worth {eff:.1f} independent "
        f"queries; {ceiling:.1f} for the same queries shuffled per query"
    )


if __name__ == "__main__":
    main()
