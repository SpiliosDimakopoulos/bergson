"""CPU run of examples/gpt2_pretrain_retrain_bank with a tiny GPT-2.

Runs the shipped configs with only paths and sizes replaced: base job and a
shard of the bank, the repeat base job, each method's scores on query set A,
the evaluation on sets A and B, then the LDS, query correlation and noise
scripts.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from bergson.data import load_scores, load_scores_loss_signed
from examples.gpt2_pretrain_retrain_bank import (
    build_corpus,
    build_queries,
    init_model,
    noise_check,
    query_correlation,
    zero_scores,
)
from examples.gpt2_pretrain_retrain_bank.run_with import run_with
from examples.gpt2_wikitext_leaderboard import lds_from_bank

EXAMPLE = Path(__file__).parents[1] / "examples" / "gpt2_pretrain_retrain_bank"
ROWS, SEQ, QUERIES, COUNT = 96, 32, 8, 4
WORDS = "the cat dog sat ran on a mat log sun rain big small red blue".split()

BANK = {
    "steps.0.validate.distributed.nproc_per_node": 1,
    "steps.0.validate.batch_size": 16,
    "steps.0.validate.grad_accum_steps": 1,
    "steps.0.validate.save_interval": 2,
    "steps.0.validate.method.count": COUNT,
    "steps.0.validate.method.fraction": 0.25,
    "steps.0.validate.query.split": "train[0:4]",
}
METHODS = {
    "trackstar": {
        "steps.0.trackstar.index_cfg.distributed.nproc_per_node": 1,
        "steps.0.trackstar.index_cfg.token_batch_size": 256,
        "steps.0.trackstar.trackstar_cfg.stats_sample_size": ROWS,
        "steps.0.trackstar.index_cfg.projection_dim": 4,
    },
    "gradient_dot": {
        "steps.0.build.index_cfg.distributed.nproc_per_node": 1,
        "steps.0.build.index_cfg.token_batch_size": 256,
        "steps.0.build.index_cfg.projection_dim": 4,
        "steps.1.score.index_cfg.distributed.nproc_per_node": 1,
        "steps.1.score.index_cfg.token_batch_size": 256,
        "steps.1.score.index_cfg.projection_dim": 4,
    },
    "ekfac": {
        "steps.0.influence.index_cfg.distributed.nproc_per_node": 1,
        "steps.0.influence.index_cfg.token_batch_size": 256,
    },
}
SCORES = {
    "trackstar": "runs/gpt2_pretrain/scores/trackstar/scores",
    "gradient_dot": "runs/gpt2_pretrain/scores/gradient_dot/scores",
    "ekfac": "runs/gpt2_pretrain/scores/ekfac/scores",
}


def _texts(n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    return [" ".join(rng.choice(WORDS, rng.integers(20, 60))) for _ in range(n)]


def _run(name: str, overrides: dict, tmp: Path) -> None:
    run_with(EXAMPLE / name, overrides, tmp / "configs" / name.replace("/", "_"))


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gpt2_pretrain_bank")
    mp = pytest.MonkeyPatch()
    mp.chdir(tmp)
    mp.setenv("WANDB_MODE", "disabled")
    data = Path("data/gpt2_pretrain")

    tok = AutoTokenizer.from_pretrained("gpt2")
    init_model.init_model(
        data / "init", "gpt2", n_layer=2, n_embd=32, n_head=2, n_positions=SEQ
    )
    rows = build_corpus.pack_rows(_texts(400, 0), tok, SEQ, ROWS)
    assert len(rows) == ROWS
    build_corpus.save_corpus(rows, data / "train", {"dataset": "fixture"})
    queries = build_queries.query_rows(_texts(40, 1), tok, 2 * QUERIES, SEQ, 16)
    build_queries.save_query_sets(queries, data)
    zero_scores.zero_scores(data / "train", data / "zero_scores")

    # The shard runs first, as on a cluster where it does not wait for the base.
    shard = BANK | {
        "steps.0.validate.method.start": 2,
        "steps.0.validate.method.stop": COUNT,
        "steps.0.validate.baseline_model": str(data / "init"),
    }
    _run("bank.yaml", shard, tmp)
    _run("bank.yaml", BANK, tmp)
    repeat = BANK | {
        "run_path": "runs/gpt2_pretrain/bank_repeat",
        "steps.0.validate.run_path": "runs/gpt2_pretrain/bank_repeat",
    }
    _run("bank.yaml", repeat, tmp)
    yield tmp
    mp.undo()


def test_bank_layout(bank):
    run = bank / "runs/gpt2_pretrain/bank"
    subsets = json.loads((run / "subsets.json").read_text())
    assert len(subsets) == COUNT
    assert all(len(s) == round(0.25 * ROWS) for s in subsets)
    assert subsets == json.loads(
        (bank / "runs/gpt2_pretrain/bank_repeat/subsets.json").read_text()
    )
    names = sorted(p.name for p in (run / "retrained").iterdir())
    assert names == ["base"] + [f"subset_{i}" for i in range(COUNT)], names
    # Interval checkpoints and the last Adam state of the base stay on disk.
    assert any((run / "checkpoints").iterdir())
    assert (run / "optimizer.pt").exists()


@pytest.fixture(scope="module")
def scored(bank):
    for method, overrides in METHODS.items():
        _run(f"methods/{method}.yaml", overrides, bank)
    return bank


@pytest.mark.parametrize("method", list(METHODS))
def test_method_scores_are_loss_signed(scored, method):
    store = str(scored / SCORES[method])
    raw = torch.from_numpy(np.asarray(load_scores(Path(store))[:]).astype(np.float32))
    signed, multi = load_scores_loss_signed(store)
    assert multi and signed.shape == (ROWS, QUERIES)
    torch.testing.assert_close(signed, -raw)


def _evaluate(tmp: Path, name: str, scores: str, query: str) -> pd.DataFrame:
    run = f"runs/gpt2_pretrain/eval/{name}"
    _run(
        "evaluate.yaml",
        {
            "run_path": run,
            "steps.0.validate.run_path": run,
            "steps.0.validate.scores": scores,
            "steps.0.validate.query.dataset": query,
        },
        tmp / name,
    )
    return pd.read_csv(tmp / run / "validation.csv")


@pytest.mark.parametrize("method", list(METHODS))
def test_evaluate_and_lds(scored, method, monkeypatch, capsys):
    val = _evaluate(
        scored, f"{method}_a", SCORES[method], "data/gpt2_pretrain/queries_a"
    )
    assert len(val) == COUNT * QUERIES
    subsets = json.loads((scored / "runs/gpt2_pretrain/bank/subsets.json").read_text())
    raw = np.asarray(load_scores(scored / SCORES[method])[:]).astype(np.float64)
    sums = val.pivot(index="subset", columns="query", values="score_sum").to_numpy()
    expected = np.stack([-raw[s].sum(0) for s in subsets])
    np.testing.assert_allclose(sums, expected, rtol=1e-4, atol=1e-6)

    path = scored / f"runs/gpt2_pretrain/eval/{method}_a/validation.csv"
    monkeypatch.setattr(
        sys, "argv", ["lds_from_bank", "--validation", str(path), "--n-boot", "50"]
    )
    lds_from_bank.main()
    monkeypatch.setattr(sys, "argv", ["query_correlation", str(path)])
    query_correlation.main()
    out = capsys.readouterr().out
    assert "LDS" in out and "independent queries" in out


def test_evaluate_query_set_b_with_zero_scores(bank):
    scored = bank
    zero = "data/gpt2_pretrain/zero_scores_b"
    zero_scores.zero_scores(
        scored / "data/gpt2_pretrain/train", scored / zero, columns=QUERIES
    )
    a = _evaluate(scored, "zero_a", zero, "data/gpt2_pretrain/queries_a")
    b = _evaluate(scored, "zero_b", zero, "data/gpt2_pretrain/queries_b")
    assert len(b) == COUNT * QUERIES
    assert not np.allclose(a["diff"], b["diff"])


def test_noise_check(bank):
    run = bank / "runs/gpt2_pretrain"
    res = noise_check.noise_check(
        run / "bank",
        run / "bank_repeat",
        str(bank / "data/gpt2_pretrain/queries_a"),
        COUNT,
        16,
    )
    assert set(res["subset_agreement"]) == {0, 1}
    assert np.isfinite(res["noise_rms"]) and res["effect_rms"] > 0
