"""Run a bergson config with some of its values replaced.

Usage:
    python examples/gpt2_pretrain_retrain_bank/run_with.py CONFIG [KEY=VALUE ...]

Each KEY is a dotted path into the config document, where a number indexes the
``steps`` list, and each VALUE is parsed as YAML. For example a shard of the
bank:

    python examples/gpt2_pretrain_retrain_bank/run_with.py \
        examples/gpt2_pretrain_retrain_bank/bank.yaml \
        steps.0.validate.method.start=2 steps.0.validate.method.stop=4 \
        steps.0.validate.baseline_model=data/gpt2_pretrain/init

The resolved config is written next to the run dir as ``<run dir>.<hash>.yaml``,
where the hash is of the resolved config, so shards launched together never
share a file, and run with ``bergson.__main__.run_config``, as ``bergson CONFIG``
would run it.
"""

import argparse
import hashlib
from pathlib import Path
from typing import Any

import yaml

from bergson.__main__ import COMMANDS, run_config
from bergson.config.config_io import read_config


def set_path(doc: Any, key: str, value: Any) -> None:
    """Set ``doc[a][b]...`` for the dotted ``key`` ``a.b...``."""
    *parents, last = key.split(".")
    for part in parents:
        doc = doc[int(part)] if isinstance(doc, list) else doc.setdefault(part, {})
    if isinstance(doc, list):
        doc[int(last)] = value
    else:
        doc[last] = value


def resolve(config: Path, overrides: dict[str, Any]) -> dict:
    """The config document of ``config`` with ``overrides`` applied."""
    doc = read_config(config)
    for key, value in overrides.items():
        set_path(doc, key, value)
    return doc


def run_with(config: Path, overrides: dict[str, Any], out: Path) -> None:
    """Write the resolved config to ``out`` and run it."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(resolve(config, overrides), sort_keys=False))
    run_config(str(out), COMMANDS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = ap.parse_args()
    overrides = {}
    for item in args.overrides:
        key, value = item.split("=", 1)
        overrides[key] = yaml.safe_load(value)
    doc = resolve(args.config, overrides)
    first = next(iter(doc["steps"][0].values()))
    text = yaml.safe_dump(doc, sort_keys=False)
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    run_dir = Path(doc.get("run_path") or first["run_path"])
    out = run_dir.with_name(f"{run_dir.name}.{digest}.yaml")
    run_with(args.config, overrides, out)


if __name__ == "__main__":
    main()
