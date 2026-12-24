"""Compare retraining noise with the effect of leaving out a subset.

Usage:
    python examples/gpt2_pretrain_retrain_bank/noise_check.py \
        runs/gpt2_pretrain/bank runs/gpt2_pretrain/bank_repeat \
        --query data/gpt2_pretrain/queries_a --subsets 10

Run this after the base job has run twice with the same seed, into ``bank``
and ``bank_repeat``, and the shards have retrained the first ``subsets``
subsets of ``bank``. For every query it measures the loss change of the
repeated base model (training noise: data order and init are the same, so
this is the nondeterminism of the GPU kernels) and of each subset model of
``bank``, both against the base model of ``bank``. If the noise is not well
below the spread of the subset effects, the LDS of 100 subsets will mostly
measure noise: raise ``fraction`` before launching the rest.

Subset models present in both runs are also compared query by query: the
Spearman correlation of their loss changes says how reproducible one subset's
effect is.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from bergson.cli.commands import Validate
from bergson.magic.data_stream import DataStream, pad_dataset_to_batch_size
from bergson.utils.utils import get_device
from bergson.utils.worker_utils import setup_data_pipeline
from bergson.validate import _load_banked_model, per_doc_query_losses


def query_losser(model: Path, query: str, batch_size: int):
    """A function from a banked model dir to the loss of every query; ``model``
    supplies the tokenizer."""
    run_cfg = Validate.from_dict(
        {
            "run_path": "",
            "model": str(model),
            "query": {"dataset": query, "chunk_length": 0, "aggregation": "none"},
            "batch_size": batch_size,
            "distributed": {"nproc_per_node": 1},
        }
    )
    device = get_device(0)
    query_ds, query_n = setup_data_pipeline(run_cfg, run_cfg.query)
    query_ds, query_n, padding = pad_dataset_to_batch_size(
        query_ds, batch_size, query_n, "Query", 0
    )
    stream = DataStream(
        query_ds,
        batch_size,
        device=device,
        input_key=run_cfg.query.prompt_column,
        weight_shape=(query_n,),
    )
    n_real = query_n - padding.num_docs

    def losses(model_dir: Path) -> np.ndarray:
        model = _load_banked_model(run_cfg, str(model_dir), device).eval()
        out = per_doc_query_losses(model, stream, query_n)[:n_real]
        return out.cpu().numpy()

    return losses


def noise_check(
    bank: Path, repeat: Path, query: str, subsets: int, batch_size: int
) -> dict:
    """Noise and subset-effect statistics of ``bank`` against ``repeat``."""
    losses = query_losser(bank / "retrained" / "base", query, batch_size)
    base = losses(bank / "retrained" / "base")
    noise = losses(repeat / "retrained" / "base") - base
    effects = np.stack(
        [losses(bank / "retrained" / f"subset_{i}") - base for i in range(subsets)]
    )
    repeated = [
        i for i in range(subsets) if (repeat / "retrained" / f"subset_{i}").exists()
    ]
    agreement = {}
    for i in repeated:
        other = losses(repeat / "retrained" / f"subset_{i}") - losses(
            repeat / "retrained" / "base"
        )
        agreement[i] = float(spearmanr(effects[i], other).statistic)
    return {
        "noise_rms": float(np.sqrt((noise**2).mean())),
        "effect_rms": float(np.sqrt((effects**2).mean())),
        "effect_spread": float(effects.std(axis=0).mean()),
        "subset_agreement": agreement,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bank", type=Path)
    ap.add_argument("repeat", type=Path)
    ap.add_argument("--query", required=True)
    ap.add_argument("--subsets", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    with torch.no_grad():
        res = noise_check(
            args.bank, args.repeat, args.query, args.subsets, args.batch_size
        )
    print(
        f"repeat noise (RMS over queries) {res['noise_rms']:.5f}; subset effects "
        f"RMS {res['effect_rms']:.5f}, spread across subsets "
        f"{res['effect_spread']:.5f}"
    )
    for i, rho in res["subset_agreement"].items():
        print(f"subset_{i}: Spearman of its effect with the repeat's {rho:.3f}")


if __name__ == "__main__":
    main()
