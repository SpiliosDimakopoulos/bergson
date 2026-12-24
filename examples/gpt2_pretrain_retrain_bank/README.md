# GPT-2 124M pretraining retrain bank

Configs and scripts for a leave-1%-out retrain bank of GPT-2 124M pretrained
from scratch on about 2.5B tokens of FineWeb-Edu (about 20 tokens per
parameter): a base model, a repeat of the base, and 100 retrains that each
leave out a random 1% of the training rows. Attribution methods are scored on
the base model and ranked by LDS against the bank, like the WikiText bank in
`examples/gpt2_wikitext_leaderboard`.

Paths are relative to the repo root. Nothing here has been run at full size:
`tests/test_gpt2_pretrain_bank.py` runs every step with a 2-layer GPT-2 on
CPU, which checks the plumbing and the sign conventions, not any result.

## Data and model

```bash
python examples/gpt2_pretrain_retrain_bank/build_corpus.py data/gpt2_pretrain/train --revision <sha>
python examples/gpt2_pretrain_retrain_bank/build_queries.py data/gpt2_pretrain --revision <sha>
python examples/gpt2_pretrain_retrain_bank/init_model.py data/gpt2_pretrain/init
python examples/gpt2_pretrain_retrain_bank/zero_scores.py data/gpt2_pretrain/train data/gpt2_pretrain/zero_scores
```

`<sha>` is a commit of `HuggingFaceFW/fineweb-edu` (`sample-10BT`); the corpus
keeps it in `manifest.json` with a hash per row. The corpus is packed into rows
of 1024 tokens, and a row is the unit the bank leaves out and the methods
score. One document in 1000 is held out from the corpus for the queries:
`queries_a` and `queries_b` hold 256 queries each, the first 1024 tokens of a
held-out document. Methods are ranked on set A; set B is a second draw from
the same documents, to check that a ranking does not depend on which queries
were drawn. The queries are random rather than chosen by hand: in the WikiText
bank 20 test queries behaved like 13 to 15 independent ones, so more queries
help more than picking them, and `query_correlation.py` reports how many
independent queries each set is worth.

## The bank

`bank.yaml` is the base job: it trains the base model (one epoch, 512 rows per
step, about 4,800 steps, fp32 weights with TF32 matmuls), saves it to
`runs/gpt2_pretrain/bank/retrained/base` with interval checkpoints and the last
Adam state, writes `subsets.json`, and retrains subsets 0 and 1. Every other
pair of subsets is an independent job that skips the base training, so all of
them can start with the base job:

```bash
bergson examples/gpt2_pretrain_retrain_bank/bank.yaml
for start in $(seq 2 2 98); do
  python examples/gpt2_pretrain_retrain_bank/run_with.py examples/gpt2_pretrain_retrain_bank/bank.yaml \
    steps.0.validate.method.start=$start steps.0.validate.method.stop=$((start + 2)) \
    steps.0.validate.baseline_model=data/gpt2_pretrain/init
done
```

Each job draws the same subsets from `seed`. Keep every slice at two or more
subsets: a slice of one subset trains and saves its model, then fails when it
correlates a single subset. A rerun of a slice retrains all its subsets, so
relaunch a failed one with the narrowest range that covers the missing
subsets. The `validation_<start>_<stop>.csv` files the jobs write come from
the zero scores and are not used.

## Noise check before the 100

Run the base job a second time into another dir, and the shards of subsets 2
to 9, then compare:

```bash
python examples/gpt2_pretrain_retrain_bank/run_with.py examples/gpt2_pretrain_retrain_bank/bank.yaml \
  run_path=runs/gpt2_pretrain/bank_repeat steps.0.validate.run_path=runs/gpt2_pretrain/bank_repeat
python examples/gpt2_pretrain_retrain_bank/noise_check.py runs/gpt2_pretrain/bank runs/gpt2_pretrain/bank_repeat \
  --query data/gpt2_pretrain/queries_a --subsets 10
```

It prints the query loss change of the repeated base model next to those of
the subsets, and how well subsets 0 and 1 agree with their repeats. If the
repeat noise is not well below the subset effects, raise `fraction` before
launching the remaining subsets.

## Scoring and LDS

`methods/trackstar.yaml`, `methods/gradient_dot.yaml` and `methods/ekfac.yaml`
score every training row against each query of set A at the base model, one
column per query. Gradient dot products are projected to 64 dimensions: the
unprojected gradients of 2.4M rows do not fit in memory. Then for each method:

```bash
python examples/gpt2_pretrain_retrain_bank/run_with.py examples/gpt2_pretrain_retrain_bank/evaluate.yaml \
  run_path=runs/gpt2_pretrain/eval/ekfac_a steps.0.validate.run_path=runs/gpt2_pretrain/eval/ekfac_a \
  steps.0.validate.scores=runs/gpt2_pretrain/scores/ekfac/scores
python examples/gpt2_wikitext_leaderboard/lds_from_bank.py --validation runs/gpt2_pretrain/eval/ekfac_a/validation.csv
python examples/gpt2_pretrain_retrain_bank/query_correlation.py runs/gpt2_pretrain/eval/ekfac_a/validation.csv
```

All three stores save their score config, so `validation.csv`'s `score_sum` is
already loss-signed and `--validation` needs no `--sign`. The test checks this
for each store. The query losses of the bank are cached per query set, so
evaluating more methods on the same set only sums scores.

## Compute (estimates, not measured)

One run is about 2.2e18 FLOP. nanoGPT, with bf16 autocast and fused attention,
needs about 6.4 A100-hours for 2.5B tokens of GPT-2 124M; bergson's trainer
runs fp32 with TF32 matmuls and no fused attention, so assume 2 to 3 times
that, 13 to 20 A100-hours per run and 1,300 to 2,000 A100-hours for the 102
runs. Scoring is a forward and backward pass over every row, about one training
run per gradient method, and about ten for EK-FAC with 256 unprojected query
gradients. The first base job measures the real time per step.

## CPU test

```bash
pytest tests/test_gpt2_pretrain_bank.py
```

It builds a fixture corpus of 96 rows of 32 tokens and 8 queries per set, runs
the base job, a shard, the repeat, the three methods, the evaluation on sets A
and B, and the LDS, query correlation and noise scripts.

On Windows the three method steps stop in `bergson build`, which moves the
partial index directory while its `gradients.bin` is still mapped
(`WinError 32`). The test passes there with that move replaced by a copy, and
the rest of it passes as is.
