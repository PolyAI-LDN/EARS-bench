#!/usr/bin/env python3
"""Check one or more EARS-bench submission directories.

    python scripts/check_submission.py submissions/my-model [--gold gold.jsonl]

A submission directory is submissions/<slug>/ with two files: meta.yaml and predictions.jsonl. The predictions are
checked with the same validator that scripts/score.py uses. --gold takes a local gold JSONL, such as the gold.jsonl
that examples/baseline.py writes, or hf:<repo>, the default. Exit status is 1 if any check fails.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as S  # noqa: E402

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*[a-z0-9]$")
META_KEYS = ["name", "organisation", "type", "url", "open_weights", "parameters", "audio_limit_s", "multi_clip", "notes"]
ALLOWED_FILES = {"meta.yaml", "predictions.jsonl", "README.md"}


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_meta(meta) -> list[str]:
    if not isinstance(meta, dict):
        return ["meta.yaml must be a mapping of keys to values"]
    errors = []
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        errors.append(f"meta.yaml is missing: {', '.join(missing)}")
    unknown = sorted(set(meta) - set(META_KEYS))
    if unknown:
        errors.append(f"meta.yaml has unknown keys: {', '.join(unknown)} (allowed: {', '.join(META_KEYS)})")
    for key in ("name", "organisation", "type", "url"):
        if key in meta and not (isinstance(meta[key], str) and meta[key].strip()):
            errors.append(f"meta.yaml: {key} must be a non-empty string")
    url = meta.get("url")
    if isinstance(url, str) and url.strip() and url != "TBD" and not re.match(r"^https?://", url):
        errors.append("meta.yaml: url must start with http:// or https:// (or be TBD)")
    for key in ("open_weights", "multi_clip"):
        if key in meta and not isinstance(meta[key], bool):
            errors.append(f"meta.yaml: {key} must be true or false")
    if "parameters" in meta and not (isinstance(meta["parameters"], str) and meta["parameters"].strip()):
        errors.append("meta.yaml: parameters must be a string such as \"8B\", or \"unknown\"")
    if "audio_limit_s" in meta and not (meta["audio_limit_s"] is None or
                                        (_is_number(meta["audio_limit_s"]) and meta["audio_limit_s"] > 0)):
        errors.append("meta.yaml: audio_limit_s must be a positive number of seconds, or null for no limit")
    if "notes" in meta and not isinstance(meta["notes"], (str, type(None))):
        errors.append("meta.yaml: notes must be a string")
    return errors


def check_dir(path: Path, gold: list[S.GoldRow], bench: S.Benchmark) -> list[str]:
    errors = []
    if not path.is_dir():
        return [f"{path} is not a directory"]
    if not SLUG_RE.match(path.name):
        errors.append(f"directory name {path.name!r} must be lowercase letters, digits and hyphens")
    extra = sorted(p.name for p in path.iterdir() if p.name not in ALLOWED_FILES)
    if extra:
        errors.append(f"unexpected files: {', '.join(extra)} (allowed: {', '.join(sorted(ALLOWED_FILES))})")
    meta_path = path / "meta.yaml"
    if not meta_path.is_file():
        errors.append("meta.yaml is missing")
    else:
        try:
            errors += check_meta(yaml.safe_load(meta_path.read_text(encoding="utf-8")))
        except yaml.YAMLError as e:
            errors.append(f"meta.yaml is not valid YAML: {e}")
    pred_path = path / "predictions.jsonl"
    if not pred_path.is_file():
        errors.append("predictions.jsonl is missing")
    else:
        preds, pred_errors = S.validate_predictions(S.read_predictions(pred_path), gold, bench)
        errors += [f"predictions.jsonl {e}" for e in pred_errors]
        if not pred_errors and not preds:
            errors.append("predictions.jsonl has no predictions")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path, help="submission directories")
    ap.add_argument("--gold", default="hf:PolyAI/EARS-bench", help="gold JSONL path or hf:<repo>")
    ap.add_argument("--sets", default=str(S.DEFAULT_SETS))
    args = ap.parse_args(argv)
    try:
        bench = S.load_sets(args.sets)
        gold = S.load_gold(args.gold, bench)
    except (S.ScoreError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    failed = False
    for d in args.dirs:
        errors = check_dir(d, gold, bench)
        if errors:
            failed = True
            print(f"FAIL {d}")
            for e in errors:
                print(f"  - {e}")
        else:
            preds = S.load_predictions(d / "predictions.jsonl", gold, bench)
            print(f"ok   {d}: {len(preds)}/{len(gold)} rows answered")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
