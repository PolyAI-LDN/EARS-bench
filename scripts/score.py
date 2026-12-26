#!/usr/bin/env python3
"""Score an EARS-bench prediction file against the gold answers.

    python scripts/score.py --predictions predictions.jsonl --gold hf:PolyAI/EARS-bench --out scores.json

The gold can be a local JSONL file (one row per line with id, set, task_type, options and answer_index) or
`hf:<repo>` to read every set config from Hugging Face. Formats are defined in docs/FORMAT.md. Exit status is 1 if the predictions fail validation.

The scores also include streaming accuracy: accuracy over the rows listed in streaming.jsonl, whose audio is cut within
0.32 s of a change in the correct answer. It needs no extra predictions.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETS = REPO_ROOT / "sets.yaml"
DEFAULT_STREAMING = REPO_ROOT / "streaming.jsonl"
STREAMING_SIDES = ("before", "after")
BENCHMARK = "EARS-bench"
SUM_TOLERANCE = 1e-3
ROUND_DIGITS = 6
GOLD_COLUMNS = ["id", "set", "task_type", "options", "answer_index"]


class ScoreError(Exception):
    """Invalid input. The message is meant for the person who made the file."""


# --------------------------------------------------------------------------------------------------- sets.yaml


@dataclass
class SetSpec:
    id: str
    source_set: str
    track: str
    metric: str
    description: str


@dataclass
class Benchmark:
    version: str
    tracks: list[dict]
    sets: list[SetSpec]
    alias: dict[str, str] = field(default_factory=dict)  # any accepted set name -> public id

    def set_by_id(self) -> dict[str, SetSpec]:
        return {s.id: s for s in self.sets}


def load_sets(path: str | Path = DEFAULT_SETS) -> Benchmark:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    tracks = [{"id": t["id"], "name": t["name"]} for t in raw["tracks"]]
    track_ids = {t["id"] for t in tracks}
    sets = []
    for s in raw["sets"]:
        metric = s.get("metric", "accuracy")
        if metric != "accuracy":
            raise ScoreError(f"sets.yaml: set {s['id']} has unknown metric {metric!r}")
        if s["track"] not in track_ids:
            raise ScoreError(f"sets.yaml: set {s['id']} has unknown track {s['track']!r}")
        sets.append(SetSpec(id=s["id"], source_set=s.get("source_set", s["id"]), track=s["track"],
                            metric=metric, description=s.get("description", "")))
    alias: dict[str, str] = {}
    for s in sets:
        for name in (s.id, s.source_set):
            if alias.get(name, s.id) != s.id:
                raise ScoreError(f"sets.yaml: name {name!r} refers to both {alias[name]} and {s.id}")
            alias[name] = s.id
    return Benchmark(version=str(raw["version"]), tracks=tracks, sets=sets, alias=alias)


def normalise_set(name: str, bench: Benchmark) -> str:
    """Map an older set name (`source_set` in sets.yaml) to its public id. Unknown names pass through unchanged."""
    return bench.alias.get(name, name)


# --------------------------------------------------------------------------------------------------- gold


@dataclass
class GoldRow:
    id: str
    set: str
    task_type: str
    options: list
    answer: int


def _gold_row(raw: dict, bench: Benchmark, where: str) -> GoldRow:
    try:
        options = list(raw["options"])
        answer = int(raw["answer_index"])
        row_id = str(raw["id"])
        set_id = normalise_set(raw.get("set") or row_id.split("/", 1)[0], bench)
    except (KeyError, TypeError, ValueError) as e:
        raise ScoreError(f"gold {where}: malformed row ({e})") from None
    if not 0 <= answer < len(options):
        raise ScoreError(f"gold {where}: answer_index {answer} out of range for {len(options)} options")
    return GoldRow(id=row_id, set=set_id, task_type=str(raw.get("task_type", "")), options=options, answer=answer)


def _load_gold_set(load_dataset, repo: str, name: str):
    try:  # parquet-backed configs: read only the answer columns, never the audio
        return load_dataset(repo, name, split="test", columns=GOLD_COLUMNS)
    except (TypeError, ValueError):
        ds = load_dataset(repo, name, split="test")
        return ds.remove_columns([c for c in ds.column_names if c not in GOLD_COLUMNS])


def _load_gold_hf(repo: str, bench: Benchmark) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError:
        raise ScoreError("reading gold from Hugging Face needs the `datasets` package: pip install datasets") from None
    rows = []
    for spec in bench.sets:
        try:
            ds = _load_gold_set(load_dataset, repo, spec.id)
        except Exception as e:  # network, auth, a missing config or an old layout: one plain line, no traceback
            detail = (str(e).strip().splitlines() or [""])[0][:200]
            raise ScoreError(f"could not read the gold answers for set {spec.id!r} from Hugging Face ({repo}): "
                             f"{type(e).__name__}: {detail}. Pass --gold gold.jsonl, which examples/baseline.py "
                             f"writes, to score offline") from None
        for r in ds:
            r = dict(r)
            r.setdefault("set", spec.id)
            rows.append(r)
    return rows


def load_gold(spec: str, bench: Benchmark) -> list[GoldRow]:
    if spec.startswith("hf:"):
        raws = [(r, f"{spec} row {r.get('id')}") for r in _load_gold_hf(spec[3:], bench)]
    else:
        raws = []
        with open(spec, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    try:
                        raws.append((json.loads(line), f"{spec}:{i}"))
                    except json.JSONDecodeError as e:
                        raise ScoreError(f"gold {spec}:{i}: not valid JSON ({e})") from None
    known = bench.set_by_id()
    gold, seen = [], set()
    for raw, where in raws:
        row = _gold_row(raw, bench, where)
        if row.set not in known:
            raise ScoreError(f"gold {where}: set {row.set!r} is not in sets.yaml")
        if row.id in seen:
            raise ScoreError(f"gold {where}: duplicate id {row.id}")
        seen.add(row.id)
        gold.append(row)
    return gold


# --------------------------------------------------------------------------------------------------- predictions


def read_predictions(path: str | Path) -> list[tuple[int, object]]:
    """Return (line number, parsed JSON or None for bad JSON) for every non-empty line."""
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append((i, json.loads(line)))
            except json.JSONDecodeError:
                out.append((i, None))
    return out


def validate_predictions(lines: list[tuple[int, object]], gold: list[GoldRow], bench: Benchmark,
                         max_errors: int = 20) -> tuple[dict[str, np.ndarray], list[str]]:
    """Check prediction lines against the gold. Returns ({public id: probs}, errors)."""
    n_options = {g.id: len(g.options) for g in gold}
    preds: dict[str, np.ndarray] = {}
    errors: list[str] = []

    def err(msg: str) -> None:
        errors.append(msg)

    for line_no, obj in lines:
        where = f"line {line_no}"
        if not isinstance(obj, dict):
            err(f"{where}: not a JSON object" if obj is not None else f"{where}: not valid JSON")
            continue
        raw_id, probs = obj.get("id"), obj.get("probs")
        if not isinstance(raw_id, str):
            err(f"{where}: missing or non-string \"id\"")
            continue
        row_id = raw_id
        where = f"line {line_no} ({raw_id})"
        if row_id not in n_options:
            err(f"{where}: unknown id")
            continue
        if row_id in preds:
            err(f"{where}: duplicate id")
            continue
        if not isinstance(probs, list) or not all(
                isinstance(p, (int, float)) and not isinstance(p, bool) for p in probs):
            err(f"{where}: \"probs\" must be a list of numbers")
            continue
        arr = np.asarray(probs, dtype=np.float64)
        if len(arr) != n_options[row_id]:
            err(f"{where}: probs has {len(arr)} values, the row has {n_options[row_id]} options")
            continue
        if not np.all(np.isfinite(arr)):
            err(f"{where}: probs contains NaN or infinity")
            continue
        if np.any(arr < 0):
            err(f"{where}: probs contains a negative value")
            continue
        total = float(arr.sum())
        if abs(total - 1.0) > SUM_TOLERANCE:
            err(f"{where}: probs sum to {total:.6f}, not 1 within {SUM_TOLERANCE}")
            continue
        preds[row_id] = arr
    if len(errors) > max_errors:
        errors = errors[:max_errors] + [f"... and {len(errors) - max_errors} more errors"]
    return preds, errors


def load_predictions(path: str | Path, gold: list[GoldRow], bench: Benchmark) -> dict[str, np.ndarray]:
    preds, errors = validate_predictions(read_predictions(path), gold, bench)
    if errors:
        raise ScoreError(f"{path}: {len(errors)} problem(s) found\n  " + "\n  ".join(errors))
    return preds


def load_streaming(path: str | Path, gold: list[GoldRow]) -> list[dict] | None:
    """Read the streaming row list (docs/FORMAT.md). Rows whose id is not in the gold are left out, so a partial gold
    scores the streaming rows it has. Returns None when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    known = {g.id for g in gold}
    rows, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                row = {"id": str(r["id"]), "side": str(r["side"]), "transition": int(r["transition"])}
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                raise ScoreError(f"{path}:{i}: malformed streaming row ({e})") from None
            if row["side"] not in STREAMING_SIDES:
                raise ScoreError(f"{path}:{i}: side must be one of {', '.join(STREAMING_SIDES)}")
            if row["id"] in seen:
                raise ScoreError(f"{path}:{i}: duplicate id {row['id']}")
            seen.add(row["id"])
            if row["id"] in known:
                rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------- metrics


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error. A row is in bin (lo, hi] when lo < conf <= hi."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(conf)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        k = int(mask.sum())
        if k:
            total += (k / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(total)


def brier(probs: list[np.ndarray], answers: list[int]) -> float:
    vals = []
    for p, a in zip(probs, answers):
        onehot = np.zeros(len(p))
        onehot[a] = 1.0
        vals.append(float(np.sum((p - onehot) ** 2)))
    return float(np.mean(vals))


def is_correct(probs: np.ndarray, answer: int) -> bool:
    """True only when the answer has the strictly highest probability. A tie for the top counts as wrong."""
    top = probs[answer]
    return bool(top > np.delete(probs, answer).max()) if len(probs) > 1 else True


def summarise(rows: list[GoldRow], preds: dict[str, np.ndarray]) -> dict:
    """Pooled metrics over a group of rows: one set, one track or the whole benchmark.

    `score` is accuracy over every row in the group, and a row missing from the predictions counts as wrong.
    `accuracy_answered`, `ece` and `brier` cover the answered rows only, and are None when there are none.
    """
    answered = [g for g in rows if g.id in preds]
    correct = np.array([is_correct(preds[g.id], g.answer) for g in answered], dtype=float)
    out: dict = {
        "rows": len(rows),
        "answered": len(answered),
        "correct": int(correct.sum()),
        "score": float(correct.sum() / len(rows)) if rows else 0.0,
        "accuracy_answered": None, "ece": None, "brier": None,
    }
    if answered:
        probs = [preds[g.id] for g in answered]
        conf = np.array([float(np.max(p)) for p in probs])
        out["accuracy_answered"] = float(correct.mean())
        out["ece"] = ece(conf, correct)
        out["brier"] = brier(probs, [g.answer for g in answered])
    return out


def _count(rows: list[GoldRow], preds: dict[str, np.ndarray]) -> dict:
    correct = sum(is_correct(preds[g.id], g.answer) for g in rows if g.id in preds)
    return {"rows": len(rows), "correct": int(correct), "score": correct / len(rows) if rows else None}


def score_streaming(gold: list[GoldRow], preds: dict[str, np.ndarray], streaming: list[dict]) -> dict | None:
    """Streaming accuracy: plain accuracy over the streaming rows, with missing rows wrong, split by side and set.
    `mean_over_sets` is the unweighted mean of the per-set scores. None when no streaming row is in the gold."""
    if not streaming:
        return None
    by_id = {g.id: g for g in gold}
    rows = [by_id[r["id"]] for r in streaming]
    side = {r["id"]: r["side"] for r in streaming}
    out = _count(rows, preds)
    for sd in STREAMING_SIDES:
        out[f"just_{sd}"] = _count([g for g in rows if side[g.id] == sd], preds)
    sets: dict[str, list[GoldRow]] = {}
    for g in rows:
        sets.setdefault(g.set, []).append(g)
    out["sets"] = {sid: _count(v, preds) for sid, v in sorted(sets.items())}
    out["mean_over_sets"] = float(np.mean([v["score"] for v in out["sets"].values()]))
    return out


def score(gold: list[GoldRow], preds: dict[str, np.ndarray], bench: Benchmark,
          streaming: list[dict] | None = None) -> dict:
    """Full score dict in the docs/FORMAT.md layout, unrounded.

    Every level pools its rows, so a set or track with more rows counts for more. The headline,
    `ears_bench_accuracy`, is the share of all gold rows that are correct. `streaming_accuracy` is the accuracy over
    the streaming rows, and None when no streaming list is given.
    """
    by_set: dict[str, list[GoldRow]] = {s.id: [] for s in bench.sets}
    for g in gold:
        by_set[g.set].append(g)
    sets = {s.id: summarise(by_set[s.id], preds) for s in bench.sets if by_set[s.id]}
    tracks = {}
    for t in bench.tracks:
        rows = [g for s in bench.sets if s.track == t["id"] for g in by_set[s.id]]
        if rows:
            tracks[t["id"]] = summarise(rows, preds)
    overall = summarise(gold, preds)
    stream = score_streaming(gold, preds, streaming or [])
    return {
        "benchmark": BENCHMARK,
        "version": bench.version,
        "ears_bench_accuracy": overall["score"],
        "rows": overall["rows"],
        "answered": overall["answered"],
        "correct": overall["correct"],
        "accuracy_answered": overall["accuracy_answered"],
        "ece": overall["ece"],
        "brier": overall["brier"],
        "streaming_accuracy": stream["score"] if stream else None,
        "tracks": tracks,
        "sets": sets,
        "streaming": stream,
    }


def rounded(obj, ndigits: int = ROUND_DIGITS):
    """Round every float so that output files are stable across platforms."""
    if isinstance(obj, float):
        return round(obj, ndigits) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: rounded(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v, ndigits) for v in obj]
    return obj


def write_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


# --------------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="prediction JSONL")
    ap.add_argument("--gold", required=True, help="gold JSONL path or hf:<repo>, e.g. hf:PolyAI/EARS-bench")
    ap.add_argument("--out", required=True, help="where to write the score JSON")
    ap.add_argument("--sets", default=str(DEFAULT_SETS), help="sets.yaml (default: the repo's)")
    ap.add_argument("--streaming", default=str(DEFAULT_STREAMING), help="streaming row list (default: the repo's)")
    args = ap.parse_args(argv)
    try:
        bench = load_sets(args.sets)
        gold = load_gold(args.gold, bench)
        preds = load_predictions(args.predictions, gold, bench)
        streaming = load_streaming(args.streaming, gold)
    except (ScoreError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    result = rounded(score(gold, preds, bench, streaming))
    write_json(result, args.out)
    print(f"{BENCHMARK} {bench.version}: EARS-bench accuracy {result['ears_bench_accuracy']:.4f}, "
          f"{result['answered']}/{result['rows']} rows answered")
    for t, v in result["tracks"].items():
        print(f"  {t:<14} {v['score']:.4f}")
    if result["streaming"]:
        st = result["streaming"]
        f4 = lambda v: "–" if v is None else f"{v:.4f}"  # noqa: E731
        print(f"  streaming accuracy {f4(st['score'])} over {st['rows']} rows "
              f"(just before {f4(st['just_before']['score'])}, just after {f4(st['just_after']['score'])})")
    if result["answered"]:
        print(f"  ECE {result['ece']:.4f}, Brier {result['brier']:.4f} over the answered rows")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
