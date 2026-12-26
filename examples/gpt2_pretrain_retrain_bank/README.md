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
were drawn. The queries are random rather than chosen by hand: in the SmolLM2
retrain banks the loss changes of the 20 queries are only weakly correlated
across subsets, so more queries help more than picking them.
`query_correlation.py` reports how many independent queries each set is worth.

## The bank

`bank.yaml` is the base job: it trains the base model (one epoch, 512 rows per
step, about 4,800 steps, fp32 weights with TF32 matmuls), saves it to
`runs/gpt2_pretrain/bank/retrained/base` with interval checkpoints and the last
Adam state, writes `subsets.json`, and retrains subsets 0 and 1. Every other
pair of subsets is a shard that skips the base training and draws the same
subsets from `seed`, so shards need not wait for the base job. Submit each
job on its own node; jobs that share a node need different `MASTER_PORT`s.

```bash
bergson examples/gpt2_pretrain_retrain_bank/bank.yaml
# one shard, here subsets 2 and 3
python examples/gpt2_pretrain_retrain_bank/run_with.py examples/gpt2_pretrain_retrain_bank/bank.yaml \
  steps.0.validate.method.start=2 steps.0.validate.method.stop=4 \
  steps.0.validate.baseline_model=data/gpt2_pretrain/init
```

Keep every slice at two or more subsets: a slice of one subset trains and
saves its model, then fails when it correlates a single subset. A rerun of a
slice retrains all its subsets, so relaunch a failed one with the narrowest
range that covers the missing subsets. The `validation_<start>_<stop>.csv`
files and the bank's `config.yaml` (written by whichever job saves last) come
from the build and are not used.

### Launch order

1. Start the base job, its repeat in another dir, and the shards of subsets 2
   to 9 for both (start 2, 4, 6, 8; for the repeat, add the two `run_path`
   overrides below and stop at 6):

   ```bash
   python examples/gpt2_pretrain_retrain_bank/run_with.py examples/gpt2_pretrain_retrain_bank/bank.yaml \
     run_path=runs/gpt2_pretrain/bank_repeat steps.0.validate.run_path=runs/gpt2_pretrain/bank_repeat
   ```

2. Read the time per step from the first few hundred steps of the base job and
   check it against the estimate below before launching more.
3. When those runs are done, compare the repeat with the bank:

   ```bash
   python examples/gpt2_pretrain_retrain_bank/noise_check.py runs/gpt2_pretrain/bank runs/gpt2_pretrain/bank_repeat \
     --query data/gpt2_pretrain/queries_a --subsets 10
   ```

   It prints the query loss change of the repeated base model next to those of
   the subsets, and how well subsets 0 to 5 agree with their repeats. As a rule
   of thumb, go on if `noise_rms` is below a third of `effect_spread` and the
   subset agreements are above 0.5; otherwise raise `fraction` first.
4. Launch the shards of subsets 10 to 99.

## Scoring and LDS

`methods/trackstar.yaml`, `methods/gradient_dot.yaml` and `methods/ekfac.yaml`
score every training row against each query of set A at the base model, one
column per query. TrackStar and gradient dot project each module's gradient to
64 x 64: the unprojected gradients of 2.4M rows do not fit in memory. Then for each method:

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
that, 13 to 20 A100-hours per run and 1,300 to 2,100 A100-hours for the 108
runs (base, repeat, 100 subsets and 6 repeated subsets). Scoring is a forward and backward pass over every row, about one training
run per gradient method, and about ten for EK-FAC with 256 unprojected query
gradients. Scoring set B as well doubles the scoring cost; scoring both sets
in one store of 512 columns and splitting the columns avoids a second pass
over the rows. The 2 to 3 times factor is a guess, which is why step 2 of the
launch order measures it.

## CPU test

```bash
pytest tests/test_gpt2_pretrain_bank.py
```

It builds a fixture corpus of 96 rows of 32 tokens and 8 queries per set, runs
a shard before the base job, the base job, the repeat, the three methods, the evaluation on sets A
and B, and the LDS, query correlation and noise scripts.

On Windows the three method steps stop in `bergson build`, which moves the
partial index directory while its `gradients.bin` is still mapped
(`WinError 32`). The test passes there with that move replaced by a copy, and
the rest of it passes as is.
