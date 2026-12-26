#!/usr/bin/env python3
"""Score every submission and rebuild the leaderboard files.

    python scripts/build_leaderboard.py --gold hf:PolyAI/EARS-bench [--generated 2026-12-01T00:00:00Z]

Reads submissions/<slug>/{meta.yaml,predictions.jsonl} and writes:
  results/<slug>.scores.json   the score.py output for each submission
  results/leaderboard.json     every model, sorted by EARS-bench accuracy (accuracy over all rows)
  results/leaderboard.csv      one row per model and set
  RESULTS.md                   the leaderboard as Markdown tables
  README.md                    the leaderboard table between the `leaderboard:start` and `leaderboard:end` comments
The output depends only on the inputs, except the `generated` timestamp in leaderboard.json. Pass --generated to fix it.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_submission as C  # noqa: E402
import score as S  # noqa: E402

META_FIELDS = ["name", "organisation", "type", "url", "open_weights", "parameters", "audio_limit_s", "multi_clip", "notes"]
CSV_FIELDS = ["slug", "name", "organisation", "set", "track", "metric", "rows", "answered", "score",
              "accuracy_answered", "ece", "brier"]
SUMMARY_FIELDS = ("score", "accuracy_answered", "answered", "rows", "ece", "brier")
README_START = "<!-- leaderboard:start -->"
README_END = "<!-- leaderboard:end -->"


def build_model(slug: str, meta: dict, scores: dict) -> dict:
    model = {"slug": slug}
    model.update({k: meta.get(k) for k in META_FIELDS})
    model.update({
        "ears_bench_accuracy": scores["ears_bench_accuracy"],
        "streaming_accuracy": scores.get("streaming_accuracy"),
        "answered": scores["answered"],
        "rows": scores["rows"],
        "ece": scores["ece"],
        "brier": scores["brier"],
        "tracks": {tid: {k: v[k] for k in SUMMARY_FIELDS} for tid, v in scores["tracks"].items()},
        "sets": {sid: {k: v[k] for k in SUMMARY_FIELDS} for sid, v in scores["sets"].items()},
    })
    return model


def fmt(v, digits: int = 3) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def model_link(m: dict) -> str:
    name = m["name"].replace("|", "\\|")
    url = m.get("url") or ""
    return f"[{name}]({url})" if url.startswith(("http://", "https://")) else name


def render_markdown(board: dict) -> str:
    tracks = board["tracks"]
    models = board["models"]
    lines = [
        "# EARS-bench results",
        "",
        f"Version {board['version']}. EARS-bench accuracy is the share of all rows a model answers correctly, from 0 "
        "to 1, and higher is better. A row the model did not answer counts as wrong. Each track score is the accuracy "
        "over the rows of that track. ECE (expected calibration error) and the Brier score cover the answered rows, "
        "and lower is better for both. Streaming accuracy is the accuracy over the rows whose audio stops within 0.32 s "
        "of a change in the correct answer (`streaming.jsonl`), so it tests answering at the right moment. "
        "`scripts/build_leaderboard.py` writes this file, so edits by hand are overwritten.",
        "",
        "## Leaderboard",
        "",
        "| # | Model | Organisation | Type | Open weights | EARS-bench accuracy | Streaming accuracy | "
        + " | ".join(t["name"] for t in tracks) + " | ECE | Brier | Answered |",
        "|---:|---|---|---|:---:|---:|---:|" + "---:|" * len(tracks) + "---:|---:|---:|",
    ]
    for i, m in enumerate(models, 1):
        cells = [str(i), model_link(m), m.get("organisation") or "", m.get("type") or "",
                 "yes" if m.get("open_weights") else "no", fmt(m["ears_bench_accuracy"]),
                 fmt(m.get("streaming_accuracy"))]
        cells += [fmt((m["tracks"].get(t["id"]) or {}).get("score")) for t in tracks]
        cells += [fmt(m["ece"]), fmt(m["brier"]), f"{m['answered']:,}/{m['rows']:,}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Scores by set",
        "",
        "We score every set by accuracy. A dash means the model answered no rows of the set."
        " Answered counts are shown where a model skipped some rows.",
        "",
        "| Set | Track | Metric | Rows | " + " | ".join(m["name"].replace("|", "\\|") for m in models) + " |",
        "|---|---|---|---:|" + "---:|" * len(models),
    ]
    for s in board["sets"]:
        cells = [f"`{s['id']}`", s["track"], s["metric"].replace("_", " "), f"{s['rows']:,}"]
        for m in models:
            ms = m["sets"].get(s["id"])
            if ms is None or ms["answered"] == 0:
                cells.append("–")
            elif ms["answered"] < ms["rows"]:
                cells.append(f"{fmt(ms['score'])} ({ms['answered']}/{ms['rows']})")
            else:
                cells.append(fmt(ms["score"]))
        lines.append("| " + " | ".join(cells) + " |")
    notes = [m for m in models if m.get("notes")]
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {m['name']}: {m['notes']}" for m in notes]
    return "\n".join(lines) + "\n"


def render_readme_table(board: dict) -> str:
    """The README's leaderboard: accuracy, streaming accuracy and the track scores, with each column's best in bold."""
    tracks = board["tracks"]
    rows = []
    for m in board["models"]:
        scores = [m["ears_bench_accuracy"], m.get("streaming_accuracy")]
        scores += [(m["tracks"].get(t["id"]) or {}).get("score") for t in tracks]
        rows.append((m, scores))
    best = [max((r[1][i] for r in rows if r[1][i] is not None), default=None) for i in range(2 + len(tracks))]
    lines = [
        "| # | Model | Organisation | Type | EARS-bench accuracy | Streaming accuracy | "
        + " | ".join(t["name"] for t in tracks) + " |",
        "|---:|---|---|---|---:|---:|" + "---:|" * len(tracks),
    ]
    for i, (m, scores) in enumerate(rows, 1):
        cells = [f"**{fmt(v)}**" if v is not None and v == best[k] else fmt(v) for k, v in enumerate(scores)]
        lines.append("| " + " | ".join([str(i), model_link(m), m.get("organisation") or "", m.get("type") or ""] + cells) + " |")
    return "\n".join(lines)


def update_readme(path: Path, board: dict) -> bool:
    """Rewrite the table between the README's leaderboard comments. Returns False if the file has no such block."""
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return False
    head, rest = text.split(README_START, 1)
    tail = rest.split(README_END, 1)[1]
    path.write_text(f"{head}{README_START}\n{render_readme_table(board)}\n{README_END}{tail}", encoding="utf-8")
    return True


def render_csv(board: dict) -> str:
    set_info = {s["id"]: s for s in board["sets"]}
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for m in board["models"]:
        full = m["_scores"]["sets"]
        for sid, v in full.items():
            w.writerow({"slug": m["slug"], "name": m["name"], "organisation": m.get("organisation"), "set": sid,
                        "track": set_info[sid]["track"], "metric": set_info[sid]["metric"], "rows": v["rows"],
                        "answered": v["answered"], **{k: ("" if v[k] is None else v[k]) for k in
                                                       ("score", "accuracy_answered", "ece", "brier")}})
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="hf:PolyAI/EARS-bench", help="gold JSONL path or hf:<repo>")
    ap.add_argument("--sets", default=str(S.DEFAULT_SETS))
    ap.add_argument("--streaming", default=str(S.DEFAULT_STREAMING))
    ap.add_argument("--submissions", type=Path, default=S.REPO_ROOT / "submissions")
    ap.add_argument("--results", type=Path, default=S.REPO_ROOT / "results")
    ap.add_argument("--markdown", type=Path, default=S.REPO_ROOT / "RESULTS.md")
    ap.add_argument("--readme", type=Path, default=None,
                    help="README whose leaderboard block to rewrite (default: README.md, when --markdown is the "
                         "repository's RESULTS.md)")
    ap.add_argument("--generated", help="ISO 8601 timestamp to write instead of the current time")
    args = ap.parse_args(argv)

    try:
        bench = S.load_sets(args.sets)
        gold = S.load_gold(args.gold, bench)
        streaming = S.load_streaming(args.streaming, gold)
    except (S.ScoreError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    rows_per_set: dict[str, int] = {}
    for g in gold:
        rows_per_set[g.set] = rows_per_set.get(g.set, 0) + 1

    models, failed = [], False
    for d in sorted(p for p in args.submissions.iterdir() if p.is_dir()):
        errors = C.check_dir(d, gold, bench)
        if errors:
            failed = True
            print(f"FAIL {d}", file=sys.stderr)
            for e in errors:
                print(f"  - {e}", file=sys.stderr)
            continue
        meta = yaml.safe_load((d / "meta.yaml").read_text(encoding="utf-8"))
        scores = S.rounded(S.score(gold, S.load_predictions(d / "predictions.jsonl", gold, bench), bench,
                                         streaming))
        model = build_model(d.name, meta, scores)
        model["_scores"] = scores
        models.append(model)
        print(f"scored {d.name}: EARS-bench accuracy {scores['ears_bench_accuracy']:.4f}, "
              f"{scores['answered']}/{scores['rows']} answered")
    if failed:
        return 1
    models.sort(key=lambda m: (-m["ears_bench_accuracy"], m["slug"]))

    generated = args.generated or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z")
    board = {
        "benchmark": S.BENCHMARK,
        "version": bench.version,
        "generated": generated,
        "tracks": bench.tracks,
        "sets": [{"id": s.id, "track": s.track, "metric": s.metric, "description": s.description,
                  "rows": rows_per_set.get(s.id, 0)} for s in bench.sets],
        "models": models,
    }

    args.results.mkdir(parents=True, exist_ok=True)
    keep = {f"{m['slug']}.scores.json" for m in models}
    for stale in args.results.glob("*.scores.json"):
        if stale.name not in keep:
            stale.unlink()
    for m in models:
        S.write_json(m["_scores"], args.results / f"{m['slug']}.scores.json")
    (args.results / "leaderboard.csv").write_text(render_csv(board), encoding="utf-8")
    args.markdown.write_text(render_markdown(board), encoding="utf-8")
    readme = args.readme or (S.REPO_ROOT / "README.md" if args.markdown == S.REPO_ROOT / "RESULTS.md" else None)
    if readme is not None:
        update_readme(readme, board)
    for m in models:
        del m["_scores"]
    S.write_json(board, args.results / "leaderboard.json")
    print(f"wrote {args.results}/ and {args.markdown} ({len(models)} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
