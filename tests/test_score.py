"""Tests for scripts/score.py, check_submission.py and build_leaderboard.py on tiny synthetic data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_leaderboard as B  # noqa: E402
import check_submission as C  # noqa: E402
import score as S  # noqa: E402

SETS_YAML = """
version: test-1
tracks:
  - {id: t1, name: Track one}
  - {id: t2, name: Track two}
sets:
  - {id: qa, source_set: qa_old_v2, track: t1, metric: accuracy, description: "Questions."}
  - {id: turns, source_set: turns, track: t1, metric: accuracy, description: "Turns."}
  - {id: other, source_set: other, track: t2, metric: accuracy, description: "Other."}
"""


def gold_rows():
    rows = []
    # qa: 4 rows, an older set name in the gold `set` field, answer 0 each
    for n in range(4):
        rows.append({"id": f"qa/{n}", "set": "qa_old_v2", "task_type": "q", "options": ["a", "b"],
                     "answer_index": 0})
    # turns: 3 'ongoing' rows and 1 'complete' row
    for n, ans in enumerate([0, 0, 0, 1]):
        rows.append({"id": f"turns/{n}", "set": "turns", "task_type": "turn_taking",
                     "options": ["ongoing", "complete"], "answer_index": ans})
    # other: 2 rows with 3 options
    for n in range(2):
        rows.append({"id": f"other/{n}", "set": "other", "task_type": "q", "options": ["x", "y", "z"],
                     "answer_index": 2})
    return rows


@pytest.fixture
def env(tmp_path):
    sets = tmp_path / "sets.yaml"
    sets.write_text(SETS_YAML)
    gold = tmp_path / "gold.jsonl"
    gold.write_text("".join(json.dumps(r) + "\n" for r in gold_rows()))
    bench = S.load_sets(sets)
    return {"tmp": tmp_path, "sets": sets, "gold_path": gold, "bench": bench, "gold": S.load_gold(str(gold), bench)}


def write_preds(path: Path, preds: dict) -> Path:
    path.write_text("".join(json.dumps({"id": k, "probs": v}) + "\n" for k, v in preds.items()))
    return path


def run_score(env, preds: dict) -> dict:
    p = write_preds(env["tmp"] / "preds.jsonl", preds)
    return S.score(env["gold"], S.load_predictions(p, env["gold"], env["bench"]), env["bench"])


# ------------------------------------------------------------------------------------------- names


def test_older_set_names_map_to_public(env):
    assert {g.set for g in env["gold"]} == {"qa", "turns", "other"}
    assert S.normalise_set("qa_old_v2", env["bench"]) == "qa"
    assert S.normalise_set("qa", env["bench"]) == "qa"


def test_ids_match_exactly(env):
    r = run_score(env, {"qa/0": [1, 0], "qa/1": [1, 0]})
    assert r["sets"]["qa"]["answered"] == 2


# ------------------------------------------------------------------------------------------- metrics


def test_accuracy(env):
    r = run_score(env, {"qa/0": [0.9, 0.1], "qa/1": [0.55, 0.45], "qa/2": [0.2, 0.8], "qa/3": [0.6, 0.4]})
    qa = r["sets"]["qa"]
    assert qa["accuracy_answered"] == pytest.approx(0.75)
    assert qa["score"] == pytest.approx(0.75)


def test_ties_for_the_top_probability_score_wrong(env):
    # the gold option (index 0) ties for the top at qa/0 and qa/1, and is strictly highest at qa/2
    r = run_score(env, {"qa/0": [0.5, 0.5], "qa/1": [0.5, 0.5], "qa/2": [0.5000001, 0.4999999],
                        "other/0": [1 / 3, 1 / 3, 1 / 3], "other/1": [0.2, 0.4, 0.4]})
    assert r["sets"]["qa"]["score"] == pytest.approx(0.25)
    assert r["sets"]["qa"]["accuracy_answered"] == pytest.approx(1 / 3)
    assert r["sets"]["other"]["score"] == 0.0


def test_uniform_submission_scores_zero(env):
    uniform = {g.id: [1 / len(g.options)] * len(g.options) for g in env["gold"]}
    r = run_score(env, uniform)
    assert all(v["score"] == 0.0 for v in r["sets"].values())
    assert r["ears_bench_accuracy"] == 0.0
    assert (r["answered"], r["rows"]) == (10, 10)


def test_is_correct():
    assert S.is_correct(np.array([0.6, 0.4]), 0)
    assert not S.is_correct(np.array([0.6, 0.4]), 1)
    assert not S.is_correct(np.array([0.4, 0.4, 0.2]), 0)
    assert S.is_correct(np.array([1.0]), 0)


def test_brier(env):
    r = run_score(env, {"qa/0": [0.9, 0.1], "qa/1": [0.2, 0.8]})
    expected = ((0.1 ** 2 + 0.1 ** 2) + (0.8 ** 2 + 0.8 ** 2)) / 2
    assert r["sets"]["qa"]["brier"] == pytest.approx(expected)


def test_ece_bin_edges_are_left_open_right_closed():
    # conf 0.7 belongs to bin (0.6, 0.7], conf 0.7000001 to (0.7, 0.8]
    conf = np.array([0.7, 0.7, 0.7000001, 1.0])
    correct = np.array([1.0, 0.0, 1.0, 1.0])
    # bins: (0.6,0.7]: 2 rows, acc 0.5, conf 0.7 -> |0.5-0.7| * 2/4 = 0.1
    #       (0.7,0.8]: 1 row, acc 1, conf 0.7000001 -> 0.2999999/4
    #       (0.9,1.0]: 1 row, acc 1, conf 1.0 -> 0
    expected = 0.1 + (1 - 0.7000001) / 4
    assert S.ece(conf, correct) == pytest.approx(expected, abs=1e-12)


def test_ece_exact_edge_value():
    # 0.5 sits in (0.4, 0.5], not (0.5, 0.6]: one bin with accuracy 1 and confidence 0.5
    assert S.ece(np.array([0.5]), np.array([1.0])) == pytest.approx(0.5)
    assert S.ece(np.array([0.5, 0.55]), np.array([1.0, 0.0])) == pytest.approx(0.5 * 0.5 + 0.5 * 0.55)


def test_ece_perfect_calibration_is_zero():
    assert S.ece(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.0


def test_unbalanced_set_uses_plain_accuracy(env):
    # 3 of the 4 turns rows are correct, so the score is 3/4 whatever the class of each row
    r = run_score(env, {"turns/0": [0.9, 0.1], "turns/1": [0.8, 0.2], "turns/2": [0.1, 0.9], "turns/3": [0.3, 0.7]})
    t = r["sets"]["turns"]
    assert t["score"] == pytest.approx(0.75)
    assert t["accuracy_answered"] == pytest.approx(0.75)
    assert set(t) == {"rows", "answered", "correct", "score", "accuracy_answered", "ece", "brier"}


def test_every_set_reports_the_same_fields(env):
    r = run_score(env, {"qa/0": [0.9, 0.1], "turns/0": [0.9, 0.1], "other/0": [0.1, 0.1, 0.8]})
    assert len({tuple(v) for v in r["sets"].values()}) == 1


def test_unknown_metric_is_rejected(tmp_path):
    p = tmp_path / "sets.yaml"
    turns = 'metric: accuracy, description: "Turns."'
    p.write_text(SETS_YAML.replace(turns, turns.replace("accuracy", "balanced_accuracy")))
    with pytest.raises(S.ScoreError, match="unknown metric"):
        S.load_sets(p)


# ------------------------------------------------------------------------------------------- missing rows


def test_missing_rows_count_as_wrong(env):
    r = run_score(env, {"qa/0": [0.9, 0.1], "qa/1": [0.9, 0.1]})
    qa = r["sets"]["qa"]
    assert (qa["rows"], qa["answered"]) == (4, 2)
    assert qa["score"] == pytest.approx(0.5)
    assert qa["accuracy_answered"] == pytest.approx(1.0)


def test_missing_rows_count_as_wrong_on_every_set(env):
    # only the 'complete' row and one 'ongoing' row answered, both correct
    r = run_score(env, {"turns/0": [0.9, 0.1], "turns/3": [0.2, 0.8]})
    t = r["sets"]["turns"]
    assert t["score"] == pytest.approx(2 / 4)
    assert t["accuracy_answered"] == pytest.approx(1.0)


def test_tracks_and_headline(env):
    r = run_score(env, {"qa/0": [0.9, 0.1], "qa/1": [0.9, 0.1], "qa/2": [0.9, 0.1], "qa/3": [0.9, 0.1],
                        "turns/0": [0.9, 0.1], "turns/1": [0.9, 0.1], "turns/2": [0.9, 0.1], "turns/3": [0.1, 0.9]})
    assert r["sets"]["other"]["score"] == 0.0
    assert r["sets"]["other"]["answered"] == 0
    assert r["sets"]["other"]["ece"] is None
    assert {t: v["score"] for t, v in r["tracks"].items()} == {"t1": pytest.approx(1.0), "t2": 0.0}
    assert r["tracks"]["t2"]["ece"] is None and r["tracks"]["t2"]["brier"] is None
    # the headline pools every row: 8 of the 10 rows are correct
    assert r["ears_bench_accuracy"] == pytest.approx(0.8)
    assert (r["correct"], r["answered"], r["rows"]) == (8, 8, 10)
    assert r["accuracy_answered"] == pytest.approx(1.0)
    assert "mean" not in r and "mean_answered_sets" not in r


def test_pooled_headline_weights_sets_by_row_count(env):
    # only the 2-row set `other` is answered, all correct. Pooled over 10 rows that is 0.2. A mean of the set
    # scores would give 1/3 and a mean of the track scores 0.5.
    r = run_score(env, {"other/0": [0.1, 0.1, 0.8], "other/1": [0.0, 0.0, 1.0]})
    assert r["sets"]["other"]["score"] == 1.0
    assert r["ears_bench_accuracy"] == pytest.approx(2 / 10)


def test_track_scores_pool_the_rows_of_their_sets(tmp_path):
    # t1 holds qa (4 rows) and turns (2 rows here). All of qa is correct and none of turns.
    sets = tmp_path / "sets.yaml"
    sets.write_text(SETS_YAML)
    bench = S.load_sets(sets)
    rows = [r for r in gold_rows() if r["id"] not in ("turns/2", "turns/3")]
    gold = tmp_path / "gold.jsonl"
    gold.write_text("".join(json.dumps(r) + "\n" for r in rows))
    g = S.load_gold(str(gold), bench)
    preds = {f"qa/{n}": np.array([1.0, 0.0]) for n in range(4)}
    preds.update({"turns/0": np.array([0.0, 1.0]), "turns/1": np.array([0.0, 1.0])})
    r = S.score(g, preds, bench)
    # pooled: 4 of 6 rows. The mean of the two set scores would be 0.5.
    assert r["tracks"]["t1"]["score"] == pytest.approx(4 / 6)
    assert (r["tracks"]["t1"]["rows"], r["tracks"]["t1"]["answered"], r["tracks"]["t1"]["correct"]) == (6, 6, 4)
    assert r["tracks"]["t2"]["score"] == 0.0 and r["tracks"]["t2"]["answered"] == 0
    assert r["ears_bench_accuracy"] == pytest.approx(4 / 8)


def test_overall_and_track_ece_and_brier_pool_the_answered_rows(env):
    preds = {"qa/0": [0.9, 0.1], "qa/1": [0.6, 0.4], "turns/3": [0.7, 0.3], "other/0": [0.2, 0.2, 0.6]}
    r = run_score(env, preds)
    answers = {"qa/0": 0, "qa/1": 0, "turns/3": 1, "other/0": 2}
    probs = [np.array(preds[k]) for k in answers]
    conf = np.array([p.max() for p in probs])
    correct = np.array([1.0, 1.0, 0.0, 1.0])
    assert r["ece"] == pytest.approx(S.ece(conf, correct))
    assert r["brier"] == pytest.approx(S.brier(probs, list(answers.values())))
    assert r["accuracy_answered"] == pytest.approx(3 / 4)
    t1 = r["tracks"]["t1"]
    assert t1["ece"] == pytest.approx(S.ece(conf[:3], correct[:3]))
    assert t1["brier"] == pytest.approx(S.brier(probs[:3], [0, 0, 1]))
    # pooled values differ from the mean of the set values
    assert r["brier"] != pytest.approx(np.mean([v["brier"] for v in r["sets"].values() if v["brier"] is not None]))


# ------------------------------------------------------------------------------------------- validation


@pytest.mark.parametrize("lines,message", [
    (['{"id": "qa/99", "probs": [1, 0]}'], "unknown id"),
    (['{"id": "qa/0", "probs": [1, 0]}', '{"id": "qa/0", "probs": [1, 0]}'], "duplicate id"),
    (['{"id": "qa_old_v2/0", "probs": [1, 0]}'], "unknown id"),
    (['{"id": "qa/0", "probs": [0.5, 0.25, 0.25]}'], "has 3 values"),
    (['{"id": "qa/0", "probs": [1.2, -0.2]}'], "negative"),
    (['{"id": "qa/0", "probs": [0.6, 0.5]}'], "sum to"),
    (['{"id": "qa/0", "probs": "0.5"}'], "list of numbers"),
    (['{"id": "qa/0", "probs": [NaN, 1]}'], "NaN"),
    (['not json'], "not valid JSON"),
    (['{"probs": [1, 0]}'], "id"),
])
def test_validation_errors(env, lines, message):
    p = env["tmp"] / "bad.jsonl"
    p.write_text("\n".join(lines) + "\n")
    _, errors = S.validate_predictions(S.read_predictions(p), env["gold"], env["bench"])
    assert errors and any(message in e for e in errors), errors


def test_sum_within_tolerance_is_accepted(env):
    r = run_score(env, {"qa/0": [0.5004, 0.5005]})
    assert r["sets"]["qa"]["answered"] == 1


def test_cli_exits_1_on_invalid_predictions(env, capsys):
    p = env["tmp"] / "bad.jsonl"
    p.write_text('{"id": "qa/99", "probs": [1, 0]}\n')
    code = S.main(["--predictions", str(p), "--gold", str(env["gold_path"]), "--out", str(env["tmp"] / "o.json"),
                   "--sets", str(env["sets"])])
    assert code == 1
    assert "unknown id" in capsys.readouterr().err


def test_cli_writes_scores(env):
    p = write_preds(env["tmp"] / "p.jsonl", {"qa/0": [0.9, 0.1]})
    out = env["tmp"] / "o.json"
    assert S.main(["--predictions", str(p), "--gold", str(env["gold_path"]), "--out", str(out),
                   "--sets", str(env["sets"])]) == 0
    data = json.loads(out.read_text())
    assert data["benchmark"] == "EARS-bench" and data["version"] == "test-1"
    assert data["sets"]["qa"]["score"] == 0.25


# ------------------------------------------------------------------------------------------- submissions


META = """name: Test Model
organisation: Test Org
type: Decision model
url: https://example.com
open_weights: true
parameters: 1B
audio_limit_s: null
multi_clip: false
notes: ""
"""


def make_submission(root: Path, slug: str, preds: dict, meta: str = META) -> Path:
    d = root / slug
    d.mkdir(parents=True)
    (d / "meta.yaml").write_text(meta)
    write_preds(d / "predictions.jsonl", preds)
    return d


def test_check_submission_ok(env):
    d = make_submission(env["tmp"] / "subs", "test-model", {"qa/0": [1, 0]})
    assert C.check_dir(d, env["gold"], env["bench"]) == []


def test_leaderboard_preserves_utf8_names_and_gold_text(env):
    subs = env["tmp"] / "subs"
    d = make_submission(subs, "test-model", {"qa/0": [1, 0]})
    name = "Łódź 音声"
    (d / "meta.yaml").write_text(META.replace("Test Model", name), encoding="utf-8")
    rows = gold_rows()
    rows[0]["options"][0] = "Łódź"
    env["gold_path"].write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    gold = S.load_gold(str(env["gold_path"]), env["bench"])
    assert gold[0].options == ["Łódź", "b"]
    assert C.check_dir(d, gold, env["bench"]) == []

    results = env["tmp"] / "results"
    markdown = env["tmp"] / "RESULTS.md"
    assert B.main(["--gold", str(env["gold_path"]), "--sets", str(env["sets"]), "--submissions", str(subs),
                   "--results", str(results), "--markdown", str(markdown)]) == 0
    assert name in markdown.read_text(encoding="utf-8")
    board = json.loads((results / "leaderboard.json").read_text(encoding="utf-8"))
    assert board["models"][0]["name"] == name


def test_check_submission_meta_errors(env):
    bad = META.replace("open_weights: true", "open_weights: maybe").replace("audio_limit_s: null",
                                                                            "audio_limit_s: long")
    d = make_submission(env["tmp"] / "subs", "test-model", {"qa/0": [1, 0]}, meta=bad)
    errors = C.check_dir(d, env["gold"], env["bench"])
    assert any("open_weights" in e for e in errors)
    assert any("audio_limit_s" in e for e in errors)


def test_check_submission_bad_predictions_and_slug(env):
    d = make_submission(env["tmp"] / "subs", "Test_Model", {"qa/0": [1, 1]})
    errors = C.check_dir(d, env["gold"], env["bench"])
    assert any("directory name" in e for e in errors)
    assert any("sum to" in e for e in errors)


def test_build_leaderboard_is_deterministic(env):
    subs = env["tmp"] / "subs"
    make_submission(subs, "model-a", {"qa/0": [1, 0], "qa/1": [1, 0]})
    make_submission(subs, "model-b", {"qa/0": [1, 0], "qa/1": [1, 0], "qa/2": [1, 0], "turns/3": [0, 1]})
    args = ["--gold", str(env["gold_path"]), "--sets", str(env["sets"]), "--submissions", str(subs),
            "--results", str(env["tmp"] / "results"), "--markdown", str(env["tmp"] / "RESULTS.md"),
            "--generated", "2026-01-01T00:00:00Z"]

    def snapshot():
        files = sorted((env["tmp"] / "results").iterdir()) + [env["tmp"] / "RESULTS.md"]
        return {f.name: f.read_text() for f in files}

    assert B.main(args) == 0
    first = snapshot()
    assert B.main(args) == 0
    assert snapshot() == first
    board = json.loads(first["leaderboard.json"])
    assert [m["slug"] for m in board["models"]] == ["model-b", "model-a"]
    assert board["generated"] == "2026-01-01T00:00:00Z"
    assert board["sets"][0] == {"id": "qa", "track": "t1", "metric": "accuracy", "description": "Questions.",
                                "rows": 4}
    fields = {"score", "accuracy_answered", "answered", "rows", "ece", "brier"}
    assert set(board["models"][0]["sets"]["qa"]) == fields
    assert set(board["models"][0]["tracks"]["t1"]) == fields
    # model-b answers 4 rows correctly out of 10, and t1 pools qa (3/4) and turns (1/4) to 4/8
    assert board["models"][0]["ears_bench_accuracy"] == pytest.approx(0.4)
    assert board["models"][0]["tracks"]["t1"]["score"] == pytest.approx(0.5)
    assert board["models"][0]["ece"] == pytest.approx(0.0) and board["models"][0]["brier"] == pytest.approx(0.0)
    assert "mean" not in board["models"][0] and "mean_answered_sets" not in board["models"][0]
    assert "| EARS-bench accuracy |" in first["RESULTS.md"] and "| ECE | Brier | Answered |" in first["RESULTS.md"]
    scores_b = json.loads(first["model-b.scores.json"])
    assert scores_b["ears_bench_accuracy"] == pytest.approx(0.4) and scores_b["correct"] == 4
    assert "accuracy_answered" in first["leaderboard.csv"].splitlines()[0]
    csv_lines = first["leaderboard.csv"].strip().splitlines()
    assert len(csv_lines) == 1 + 2 * 3
    assert "model-a.scores.json" in first and "model-b.scores.json" in first


# ------------------------------------------------------------------------------------------- Hugging Face gold


def _fake_datasets(monkeypatch, error: Exception):
    import types

    def load_dataset(*args, **kwargs):
        raise error

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))


@pytest.mark.parametrize("error", [ValueError("BuilderConfig 'qa' not found. Available: ['x']\nmore lines"),
                                   ConnectionError("401 Client Error: Unauthorized"),
                                   FileNotFoundError("Dataset 'PolyAI/EARS-bench' doesn't exist on the Hub")])
def test_hf_gold_failure_is_one_plain_line(env, monkeypatch, error):
    _fake_datasets(monkeypatch, error)
    with pytest.raises(S.ScoreError) as e:
        S.load_gold("hf:PolyAI/EARS-bench", env["bench"])
    msg = str(e.value)
    assert "\n" not in msg and "--gold gold.jsonl" in msg and "'qa'" in msg


def test_cli_prints_hf_gold_failure_without_traceback(env, monkeypatch, capsys):
    _fake_datasets(monkeypatch, ValueError("BuilderConfig 'qa' not found."))
    d = make_submission(env["tmp"] / "subs", "test-model", {"qa/0": [1, 0]})
    assert C.main([str(d), "--gold", "hf:PolyAI/EARS-bench", "--sets", str(env["sets"])]) == 1
    p = write_preds(env["tmp"] / "p.jsonl", {"qa/0": [1, 0]})
    assert S.main(["--predictions", str(p), "--gold", "hf:PolyAI/EARS-bench", "--out", str(env["tmp"] / "s.json"),
                   "--sets", str(env["sets"])]) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 2 and all(line.startswith("error: could not read the gold answers") for line in err)


@pytest.mark.parametrize("value, ok", [('"8B"', True), ("8B", True), ('"unknown"', True), ("null", False),
                                       ("8", False), ('""', False)])
def test_parameters_is_a_string_or_unknown(value, ok):
    import yaml

    meta = yaml.safe_load(META.replace("parameters: 1B", f"parameters: {value}"))
    errors = C.check_meta(meta)
    assert (errors == []) == ok, errors


# ------------------------------------------------------------------------------------------- streaming


def write_streaming(env, rows: list[dict]) -> Path:
    p = env["tmp"] / "streaming.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


STREAM_ROWS = [
    {"id": "turns/0", "side": "before", "transition": 0},
    {"id": "turns/3", "side": "after", "transition": 0},
    {"id": "qa/0", "side": "after", "transition": 1},
    {"id": "not/in_gold", "side": "after", "transition": 2},
]


def test_streaming_accuracy_pools_listed_rows_and_splits_sides(env):
    streaming = S.load_streaming(write_streaming(env, STREAM_ROWS), env["gold"])
    assert [r["id"] for r in streaming] == ["turns/0", "turns/3", "qa/0"]  # ids not in the gold are left out
    p = write_preds(env["tmp"] / "p.jsonl", {"turns/0": [0.9, 0.1], "turns/3": [0.9, 0.1]})  # qa/0 missing: wrong
    res = S.score(env["gold"], S.load_predictions(p, env["gold"], env["bench"]), env["bench"], streaming)
    st = res["streaming"]
    assert (st["rows"], st["correct"]) == (3, 1) and res["streaming_accuracy"] == pytest.approx(1 / 3)
    assert st["just_before"] == {"rows": 1, "correct": 1, "score": 1.0}
    assert st["just_after"] == {"rows": 2, "correct": 0, "score": 0.0}
    assert st["sets"]["turns"]["score"] == 0.5 and st["sets"]["qa"]["score"] == 0.0
    assert st["mean_over_sets"] == pytest.approx(0.25)


def test_streaming_is_null_without_a_list(env, tmp_path):
    res = run_score(env, {"qa/0": [0.9, 0.1]})
    assert res["streaming"] is None and res["streaming_accuracy"] is None
    assert S.load_streaming(tmp_path / "missing.jsonl", env["gold"]) is None


@pytest.mark.parametrize("row, message", [
    ({"id": "qa/0", "side": "during", "transition": 0}, "side must be"),
    ({"id": "qa/0", "side": "after"}, "malformed"),
])
def test_streaming_list_errors(env, row, message):
    with pytest.raises(S.ScoreError, match=message):
        S.load_streaming(write_streaming(env, [row]), env["gold"])


def test_repo_streaming_list_is_well_formed():
    rows = [json.loads(x) for x in open(S.DEFAULT_STREAMING)]
    assert len(rows) == len({r["id"] for r in rows}) == 911
    assert {r["side"] for r in rows} == {"before", "after"}
    assert sum(r["side"] == "before" for r in rows) == 216


def test_check_submission_needs_a_type(env):
    d = make_submission(env["tmp"] / "subs", "test-model", {"qa/0": [1, 0]}, meta=META.replace("type: Decision model\n", ""))
    assert C.check_dir(d, env["gold"], env["bench"]) == ["meta.yaml is missing: type"]


def test_build_leaderboard_rewrites_the_readme_table(env):
    subs = env["tmp"] / "subs"
    make_submission(subs, "model-a", {"qa/0": [1, 0], "qa/1": [1, 0]})
    make_submission(subs, "model-b", {"qa/0": [1, 0], "qa/1": [1, 0], "qa/2": [1, 0], "turns/3": [0, 1]})
    readme = env["tmp"] / "README.md"
    readme.write_text("Before.\n\n<!-- leaderboard:start -->\nold table\n<!-- leaderboard:end -->\n\nAfter.\n")
    args = ["--gold", str(env["gold_path"]), "--sets", str(env["sets"]), "--submissions", str(subs),
            "--results", str(env["tmp"] / "results"), "--markdown", str(env["tmp"] / "RESULTS.md"),
            "--readme", str(readme), "--generated", "2026-01-01T00:00:00Z"]
    assert B.main(args) == 0
    first = readme.read_text()
    assert first.startswith("Before.\n\n<!-- leaderboard:start -->\n| # | Model | Organisation | Type | EARS-bench accuracy |")
    assert first.endswith("<!-- leaderboard:end -->\n\nAfter.\n") and "old table" not in first
    rows = [line for line in first.splitlines() if line.startswith(("| 1 |", "| 2 |"))]
    assert len(rows) == 2 and "**" in rows[0] and all("| Test Org | Decision model |" in row for row in rows)
    assert B.main(args) == 0
    assert readme.read_text() == first
    plain = env["tmp"] / "PLAIN.md"
    plain.write_text("No block here.\n")
    assert B.main(args[:-4] + ["--readme", str(plain), "--generated", "2026-01-01T00:00:00Z"]) == 0
    assert plain.read_text() == "No block here.\n"


def test_site_build_renders_the_example_rows(tmp_path):
    import build_site as W
    examples = json.loads((W.ROOT / "site" / "examples" / "examples.json").read_text())
    out = W.render_examples(examples)
    assert out.count('<article class="example"') == len(examples) >= 1
    for ex in examples:
        assert out.count(f'id="example-{ex["id"].replace("/", "-")}"') == 1
        for turn in ex["turns"]:
            if turn["clip"]:
                assert (W.ROOT / "site" / "examples" / turn["clip"]).is_file()
                assert f'src="examples/{turn["clip"]}"' in out
    assert out.count("data-correct") == len(examples)


def test_site_build_falls_back_to_sample_on_pre_v1_results(tmp_path, monkeypatch, capsys):
    import build_site as W
    old = tmp_path / "leaderboard.json"
    old.write_text(json.dumps({"models": [{"slug": "x", "name": "X", "mean": 0.5}], "sets": [], "tracks": []}))
    monkeypatch.setattr(W, "RESULTS", old)
    lb, sample = W.load_leaderboard(None)
    assert sample and "ears_bench_accuracy" in lb["models"][0]
    assert "predates v1.0" in capsys.readouterr().err
    new = tmp_path / "new.json"
    new.write_text(json.dumps({"models": [{"ears_bench_accuracy": 0.5}], "sets": [], "tracks": []}))
    monkeypatch.setattr(W, "RESULTS", new)
    assert W.load_leaderboard(None) == ({"models": [{"ears_bench_accuracy": 0.5}], "sets": [], "tracks": []}, False)
