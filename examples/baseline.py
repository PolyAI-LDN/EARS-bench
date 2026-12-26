#!/usr/bin/env python3
"""Write EARS-bench predictions for a simple baseline, plus the gold answers for offline scoring.

    pip install -r scripts/requirements.txt datasets
    python examples/baseline.py --baseline first --out predictions.jsonl --gold-out gold.jsonl
    python scripts/score.py --predictions predictions.jsonl --gold gold.jsonl --out scores.json

Baselines:
  uniform  gives every option the same probability. Ties score wrong, so this scores 0.
  first    gives the first option probability 1.
  random   gives one option, picked at random with --seed, probability 1.

The script loads every set from Hugging Face with `datasets`, reading only the id, set, task_type, options and
answer columns, so no audio is decoded. To run a real model, replace `predict()` and load the audio columns too.
Cast them to `datasets.Audio(decode=False)` and decode the FLAC bytes with `soundfile`, as the README shows, unless
you have installed `torchcodec` and FFmpeg.
`--data` also takes a local copy of the dataset, a directory with README.md and data/<set>/*.parquet.
"""
from __future__ import annotations

import argparse
import json
import random

import datasets

COLUMNS = ["id", "set", "task_type", "options", "answer_index"]


def load_set(data: str, name: str) -> datasets.Dataset:
    try:  # parquet configs: read only the text columns, never the audio
        return datasets.load_dataset(data, name, split="test", columns=COLUMNS)
    except (TypeError, ValueError):
        ds = datasets.load_dataset(data, name, split="test")
        return ds.remove_columns([c for c in ds.column_names if c not in COLUMNS])


def predict(row: dict, baseline: str, rng: random.Random) -> list[float]:
    """One probability per option, in the order of row["options"]. Replace this with your model.

    A model would read the clips from row["audio_1"], row["audio_2"] and so on, in the order the turns of
    row["context"] name them, then score each option.
    """
    n = len(row["options"])
    if baseline == "uniform":
        return [1 / n] * n
    pick = 0 if baseline == "first" else rng.randrange(n)
    return [1.0 if k == pick else 0.0 for k in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", choices=["uniform", "first", "random"], default="first")
    ap.add_argument("--seed", type=int, default=0, help="seed for --baseline random")
    ap.add_argument("--data", default="PolyAI/EARS-bench", help="Hugging Face repo id or local dataset directory")
    ap.add_argument("--out", default="predictions.jsonl", help="where to write the predictions")
    ap.add_argument("--gold-out", default="gold.jsonl", help="where to write the gold answers, for score.py --gold")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    n_rows = 0
    with open(args.out, "w", encoding="utf-8") as preds, open(args.gold_out, "w", encoding="utf-8") as gold:
        for name in sorted(datasets.get_dataset_config_names(args.data)):
            ds = load_set(args.data, name)
            for row in ds:
                preds.write(json.dumps({"id": row["id"], "probs": predict(row, args.baseline, rng)}) + "\n")
                gold.write(json.dumps({c: row[c] for c in COLUMNS}) + "\n")
            n_rows += len(ds)
            print(f"{name}: {len(ds)} rows")
    print(f"wrote {n_rows} predictions to {args.out} and the gold answers to {args.gold_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
