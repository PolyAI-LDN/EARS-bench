"""Build the EARS-bench Pages site into _site/.

Copies site/ into the output directory and fills the marked slots in site/index.html with the headline counts, the
leaderboard, the scores by set, the example rows and the tracks and sets. The scores come from
results/leaderboard.json. If that file does not exist yet, the build uses site/fixtures/leaderboard.sample.json and
shows a banner saying the scores are sample data. The example rows come from site/examples/examples.json. The build also renders docs/FORMAT.md and SUBMITTING.md to
_site/docs/format.html and _site/docs/submitting.html.

Usage: python scripts/build_site.py [--out _site] [--leaderboard results/leaderboard.json | --sample]
Preview: python3 -m http.server 8547 --bind 127.0.0.1 --directory _site
Requires Python 3.11 with markdown and pyyaml (scripts/requirements-site.txt).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/PolyAI-LDN/EARS-bench"
DATASET_URL = "https://huggingface.co/datasets/PolyAI/EARS-bench"
RESULTS = ROOT / "results" / "leaderboard.json"
FIXTURE = ROOT / "site" / "fixtures" / "leaderboard.sample.json"
EXAMPLES = ROOT / "site" / "examples" / "examples.json"
STREAMING = ROOT / "streaming.jsonl"

# Markdown files rendered to pages under _site/docs/, keyed by their path in the repo.
DOC_PAGES = {
    "docs/FORMAT.md": "format.html",
    "SUBMITTING.md": "submitting.html",
}

METRIC_NAMES = {"accuracy": "Accuracy"}

# What each track asks about, keyed by track id. The README's track table says the same.
TRACK_BLURBS = {
    "conversation": "Turn-taking, who the caller is talking to, gaps and overlaps, telephony tones, phone menus, "
                    "the agent's own voice echoing back, and what a caller wants before they finish",
    "speakers": "Diarization, speaker identity, which voice said which words, and whether a voice is real or "
                "synthetic",
    "delivery": "How the words are said, such as stress, intonation, emotion, whispering and speaking rate",
    "sound": "Sound events, timing and counts, comparisons between two clips, changes within a recording, and music",
    "content": "Keywords, spelled codes, reasoning over long calls, tracking a form-filling call, judging an agent's "
               "reply, answering from the audio alone, speech in other languages, and mistakes in synthesised speech",
}

SAMPLE_BANNER = (
    '<div class="notice-banner" role="note">This leaderboard shows sample data. Example model A and '
    "Example model B are made up.</div>"
)

DOC_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · EARS-bench</title>
<meta name="color-scheme" content="light dark">
<link rel="icon" href="../favicon.ico" sizes="32x32">
<link rel="icon" type="image/svg+xml" href="../favicon.svg">
<link rel="stylesheet" href="../style.css">
</head>
<body>
<header class="topbar">
  <a class="brand" href="../"><span class="brand-org">PolyAI</span><span class="brand-sep">/</span><span class="brand-model">EARS-bench</span></a>
  <div class="links">
    <a class="btn btn-small" href="../#leaderboard">Leaderboard</a>
    <a class="btn btn-small" href="{repo}">GitHub</a>
  </div>
</header>
<main class="prose doc">
{body}
</main>
<footer class="footer">
  <div class="footer-in">
    <p><b>EARS-bench</b> is released by PolyAI.</p>
    <ul>
      <li><a href="{dataset}">Dataset</a></li>
      <li><a href="{repo}">GitHub</a></li>
      <li><a href="{source}">Source of this page</a></li>
    </ul>
  </div>
</footer>
</body>
</html>
"""


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def dec(value) -> str:
    return "–" if value is None else f"{value:.3f}"


def count(n: int) -> str:
    return f"{n:,}"


def load_leaderboard(path: Path | None, sample: bool = False) -> tuple[dict, bool]:
    """Return the leaderboard and whether it is the sample fixture."""
    if sample:
        return json.loads(FIXTURE.read_text(encoding="utf-8")), True
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8")), False
    if RESULTS.exists():
        lb = json.loads(RESULTS.read_text(encoding="utf-8"))
        if all("ears_bench_accuracy" in m for m in lb.get("models", [])):
            return lb, False
        # results/ from before v1.0 (mean of set scores, no ears_bench_accuracy). CI rebuilds it after the next
        # leaderboard run; until then show the sample data rather than fail the Pages build.
        print(f"warning: {RESULTS} predates v1.0 (no ears_bench_accuracy); building from the sample fixture",
              file=sys.stderr)
    return json.loads(FIXTURE.read_text(encoding="utf-8")), True


def model_name(m: dict) -> str:
    name = esc(m["name"])
    url = m.get("url") or ""
    if url.startswith(("https://", "http://")):
        return f'<a href="{esc(url)}">{name}</a>'
    return name


def best_values(lb: dict) -> dict[str, float]:
    """The best value of each leaderboard column: the highest accuracy, and the lowest ECE and Brier score."""
    columns: dict[str, list[float]] = {}
    for m in lb["models"]:
        values = {"ears": m["ears_bench_accuracy"], "streaming": m.get("streaming_accuracy")}
        values.update({t["id"]: (m["tracks"].get(t["id"]) or {}).get("score") for t in lb["tracks"]})
        for key, value in values.items():
            if value is not None:
                columns.setdefault(key, []).append(value)
        for key in ("ece", "brier"):
            if m.get(key) is not None:
                columns.setdefault(key, []).append(-m[key])
    return {key: max(values) for key, values in columns.items()}


def render_leaderboard(lb: dict) -> str:
    tracks = lb["tracks"]
    best = best_values(lb)
    head = [
        '<th scope="col" class="n rank">#</th>',
        '<th scope="col" data-sort="text">Model</th>',
        '<th scope="col" data-sort="text">Organisation</th>',
        '<th scope="col" data-sort="text">Type</th>',
        '<th scope="col" data-sort="text">Open weights</th>',
        '<th scope="col" class="n" data-sort="num" aria-sort="descending">EARS-bench accuracy</th>',
        '<th scope="col" class="n" data-sort="num"><abbr title="Accuracy on the rows cut within 0.32 s of a change in '
        'the answer">Streaming accuracy</abbr></th>',
    ]
    head += [f'<th scope="col" class="n" data-sort="num">{esc(t["name"])}</th>' for t in tracks]
    head += [
        '<th scope="col" class="n" data-sort="num"><abbr title="Expected calibration error">ECE</abbr></th>',
        '<th scope="col" class="n" data-sort="num">Brier</th>',
        '<th scope="col" class="n" data-sort="num">Rows answered</th>',
    ]

    def cell(key: str, value, missing: int, cls: str = "n") -> str:
        """A score cell. The best score of its column is bold."""
        shown = dec(value)
        if value is not None and best.get(key) == (-value if key in ("ece", "brier") else value):
            shown = f'<strong class="best">{shown}</strong>'
        return f'<td class="{cls}" data-v="{missing if value is None else value}">{shown}</td>'

    body = []
    note_no = {}
    for m in lb["models"]:
        if m.get("notes"):
            note_no[m["name"]] = len(note_no) + 1
    for rank, m in enumerate(lb["models"], 1):
        n = note_no.get(m["name"])
        mark = f'<sup class="fn"><a href="#run-note-{n}" aria-label="Note {n}">{n}</a></sup>' if n else ""
        cells = [
            f'<td class="n rank" data-v="{rank}">{rank}</td>',
            f'<th scope="row" data-v="{esc(m["name"])}">{model_name(m)}{mark}</th>',
            f"<td>{esc(m.get('organisation'))}</td>",
            f"<td>{esc(m.get('type'))}</td>",
            f"<td>{'Yes' if m.get('open_weights') else 'No'}</td>",
            cell("ears", m["ears_bench_accuracy"], -1, "n mean"),
            cell("streaming", m.get("streaming_accuracy"), -1),
        ]
        cells += [cell(t["id"], (m["tracks"].get(t["id"]) or {}).get("score"), -1) for t in tracks]
        cells += [cell(k, m.get(k), 99) for k in ("ece", "brier")]
        frac = m["answered"] / m["rows"] if m["rows"] else 0
        cells.append(f'<td class="n" data-v="{frac}">{count(m["answered"])} / {count(m["rows"])}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    if not body:
        body.append(f'<tr><td colspan="{len(head)}">No submissions yet.</td></tr>')
    notes = "".join(
        f'<li id="run-note-{note_no[m["name"]]}"><span class="fn-model">{esc(m["name"])}</span> {esc(m["notes"])}</li>'
        for m in lb["models"]
        if m["name"] in note_no
    )
    run_notes = (
        f'<details class="table-note run-notes"><summary>How each model was run ({len(note_no)} notes)</summary>'
        f"<ol>{notes}</ol></details>"
        if note_no
        else ""
    )
    return (
        '<div class="table-box">'
        '<div class="table-head"><span>EARS-bench leaderboard</span>'
        '<span>Accuracy from 0 to 1, higher is better. ECE and Brier, lower is better</span></div>'
        '<div class="table-scroll"><table data-sortable>'
        f"<thead><tr>{''.join(head)}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
        f"{run_notes}"
        "</div>"
    )


def render_per_set(lb: dict) -> str:
    models = lb["models"]
    if not models:
        return ""
    head = '<th scope="col">Set</th>' + "".join(f'<th scope="col" class="n">{esc(m["name"])}</th>' for m in models)
    body = []
    for t in lb["tracks"]:
        body.append(f'<tr class="group"><th scope="rowgroup" colspan="{len(models) + 1}">'
                    f'<span class="group-label">{esc(t["name"])}</span></th></tr>')
        for s in (s for s in lb["sets"] if s["track"] == t["id"]):
            cells = [f'<th scope="row"><span class="set-id">{esc(s["id"])}</span></th>']
            scores = [(m["sets"].get(s["id"]) or {}) for m in models]
            top = max((r["score"] for r in scores if r.get("answered")), default=None)
            for r in scores:
                if not r.get("answered"):
                    cells.append(f'<td class="n">{dec(0.0)}<span class="sub">not answered</span></td>')
                    continue
                sub = f"ECE {r['ece']:.3f}" if r.get("ece") is not None else "ECE –"
                if r["answered"] < r["rows"]:
                    sub += f" · {count(r['answered'])}/{count(r['rows'])} rows"
                shown = f'<strong class="best">{dec(r["score"])}</strong>' if r["score"] == top else dec(r["score"])
                cells.append(f'<td class="n">{shown}<span class="sub">{sub}</span></td>')
            body.append("<tr>" + "".join(cells) + "</tr>")
    note = (
        "Each cell gives the accuracy and, below it, the expected calibration error (ECE), where lower is better. "
        "The highest accuracy on each set is bold. A row count appears when the model answered only some of the "
        "set's rows."
    )
    return (
        f'<details class="table-box fold"><summary class="table-head"><span>Scores by set, for all {len(lb["sets"])} '
        "sets</span><span>Accuracy from 0 to 1, higher is better</span></summary>"
        f'<div class="table-scroll"><table class="pin-first"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>'
        f'<div class="table-note"><p>{note}</p></div>'
        "</details>"
    )


def render_stats(lb: dict) -> str:
    """The headline counts under the hero, from the leaderboard's set list and streaming.jsonl."""
    streaming = sum(1 for line in STREAMING.read_text(encoding="utf-8").splitlines() if line.strip())
    stats = [
        (count(sum(s["rows"] for s in lb["sets"])), "questions"),
        (count(len(lb["sets"])), "sets"),
        (count(len(lb["tracks"])), "tracks"),
        (count(streaming), "streaming questions"),
    ]
    items = "".join(f"<div><dt>{esc(label)}</dt><dd>{esc(value)}</dd></div>" for value, label in stats)
    return f'<dl class="stats">{items}</dl>'


def render_examples(examples: list[dict]) -> str:
    cards = []
    for ex in examples:
        turns = []
        for turn in ex["turns"]:
            text = f"<p>{esc(turn['text'])}</p>" if turn["text"] else ""
            audio = (
                f'<audio controls preload="none" src="examples/{esc(turn["clip"])}"></audio>' if turn["clip"] else ""
            )
            turns.append(f'<li><span class="role">{esc(turn["role"])}</span><div class="turn">{text}{audio}</div></li>')
        system = (
            '<details class="ex-system"><summary>System prompt</summary>'
            f"<pre>{esc(ex['system_prompt'].strip())}</pre></details>"
            if ex["system_prompt"].strip()
            else ""
        )
        options = "".join(
            f'<li><button type="button" class="opt"{" data-correct" if i == ex["answer_index"] else ""}>'
            f"{esc(option)}</button></li>"
            for i, option in enumerate(ex["options"])
        )
        answer = esc(ex["options"][ex["answer_index"]])
        cards.append(
            f'<article class="example" id="example-{esc(ex["id"].replace("/", "-"))}">'
            f'<p class="ex-tag">{esc(ex["track"])}<span class="sep">·</span><span class="set-id">{esc(ex["id"])}</span></p>'
            f"<h3>{esc(ex['title'])}</h3>"
            f'<p class="ex-shows">{esc(ex["shows"])}</p>'
            f"{system}"
            f'<ol class="ex-turns">{"".join(turns)}</ol>'
            f'<p class="ex-question">{esc(ex["question"])}</p>'
            f'<ul class="ex-options">{options}</ul>'
            f'<details class="ex-answer"><summary>Show the answer</summary><p>{answer}</p></details>'
            "</article>"
        )
    return '<div class="examples">' + "".join(cards) + "</div>"


def render_tracks(lb: dict) -> str:
    summary, lists = [], []
    for t in lb["tracks"]:
        sets = [s for s in lb["sets"] if s["track"] == t["id"]]
        rows = sum(s["rows"] for s in sets)
        summary.append(
            "<tr>"
            f'<th scope="row"><a href="#track-{esc(t["id"])}">{esc(t["name"])}</a></th>'
            f'<td class="n">{len(sets)}</td><td class="n">{count(rows)}</td>'
            f'<td class="desc">{esc(TRACK_BLURBS.get(t["id"], ""))}</td>'
            "</tr>"
        )
        body = "".join(
            "<tr>"
            f'<th scope="row"><span class="set-id">{esc(s["id"])}</span></th>'
            f'<td class="desc">{esc(s["description"])}</td>'
            f'<td><span class="metric">{esc(METRIC_NAMES.get(s["metric"], s["metric"]))}</span></td>'
            f'<td class="n">{count(s["rows"])}</td>'
            "</tr>"
            for s in sets
        )
        lists.append(
            f'<details class="table-box fold track" id="track-{esc(t["id"])}">'
            f'<summary class="table-head"><span>{esc(t["name"])}</span>'
            f"<span>{len(sets)} sets · {count(rows)} rows</span></summary>"
            '<div class="table-scroll"><table>'
            '<thead><tr><th scope="col">Set</th><th scope="col">What it asks</th><th scope="col">Metric</th>'
            '<th scope="col" class="n">Rows</th></tr></thead>'
            f"<tbody>{body}</tbody></table></div></details>"
        )
    return (
        '<div class="table-box"><div class="table-scroll"><table>'
        '<thead><tr><th scope="col">Track</th><th scope="col" class="n">Sets</th><th scope="col" class="n">Rows</th>'
        '<th scope="col">What the questions ask about</th></tr></thead>'
        f'<tbody>{"".join(summary)}</tbody></table></div></div>'
        '<div class="tracks">' + "".join(lists) + "</div>"
    )


def fill(template: str, slots: dict[str, str]) -> str:
    for name, content in slots.items():
        marker = f"<!--build:{name}-->"
        if marker not in template:
            sys.exit(f"site/index.html has no {marker} slot")
        template = template.replace(marker, content)
    return template


def rewrite_links(body: str, md_rel: str) -> str:
    """Point repo-relative links at the rendered pages, or at the file on GitHub."""
    base = Path(md_rel).parent

    def fix(m: re.Match) -> str:
        attr, href = m.group(1), m.group(2)
        if re.match(r"^[a-z][a-z0-9+.-]*:|^#|^/", href):
            return m.group(0)
        path, _, frag = href.partition("#")
        target = (ROOT / base / path).resolve()
        try:
            rel = target.relative_to(ROOT).as_posix()
        except ValueError:
            return m.group(0)
        if rel in DOC_PAGES:
            new = DOC_PAGES[rel]
        else:
            kind = "tree" if target.is_dir() or path.endswith("/") else "blob"
            new = f"{REPO_URL}/{kind}/main/{rel}"
        if frag:
            new += "#" + frag
        return f'{attr}="{html.escape(new)}"'

    return re.sub(r'(href)="([^"]*)"', fix, body)


def render_doc(md_rel: str) -> str:
    text = (ROOT / md_rel).read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    body = rewrite_links(body, md_rel)
    m = re.search(r"^#\s+(.+)$", text, re.M)
    title = m.group(1).strip() if m else Path(md_rel).stem
    return DOC_PAGE.format(
        title=esc(title), body=body, repo=REPO_URL, dataset=DATASET_URL, source=f"{REPO_URL}/blob/main/{md_rel}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "_site", help="output directory (default: _site)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--leaderboard", type=Path, default=None,
                     help="leaderboard JSON (default: results/leaderboard.json, else the sample fixture)")
    src.add_argument("--sample", action="store_true", help="build from the sample fixture")
    args = ap.parse_args()

    lb, sample = load_leaderboard(args.leaderboard, args.sample)
    if args.out.exists():
        shutil.rmtree(args.out)
    shutil.copytree(ROOT / "site", args.out, ignore=shutil.ignore_patterns("fixtures", "picks.yaml"))

    index = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    index = fill(index, {
        "banner": SAMPLE_BANNER if sample else "",
        "stats": render_stats(lb),
        "leaderboard": render_leaderboard(lb),
        "per-set": render_per_set(lb),
        "examples": render_examples(json.loads(EXAMPLES.read_text(encoding="utf-8"))),
        "tracks": render_tracks(lb),
    })
    (args.out / "index.html").write_text(index, encoding="utf-8")

    docs = args.out / "docs"
    docs.mkdir(exist_ok=True)
    for md_rel, page in DOC_PAGES.items():
        (docs / page).write_text(render_doc(md_rel), encoding="utf-8")

    source = "the sample fixture" if sample else args.leaderboard or "results/leaderboard.json"
    print(f"built {args.out} from {source}: {len(lb['models'])} models, {len(lb['sets'])} sets")


if __name__ == "__main__":
    main()
