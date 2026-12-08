# Data, prediction and score formats

This page defines the files that the scorer, the submission check and the leaderboard read. Sets and tracks are
listed in [`sets.yaml`](../sets.yaml).

## Benchmark rows

The dataset lives on Hugging Face at [`PolyAI/EARS-bench`](https://huggingface.co/datasets/PolyAI/EARS-bench), one
config per set, with a single `test` split. Each row is one multiple-choice question about one or more audio clips.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Unique row id, `<set>/<n>`. Predictions are matched on it. The numbers skip the rows we removed after review. |
| `set` | string | Set id from `sets.yaml`. |
| `track` | string | Track id from `sets.yaml`. |
| `task_type` | string | Question type within the set. |
| `audio_1` to `audio_N` | audio or null | 16 kHz mono FLAC clips in conversation order. A row with fewer than N clips has nulls in the last columns. |
| `context` | list of `{role, text, audio}` | The conversation turns in order, described below. |
| `system_prompt` | string | The agent's instructions, if the question has any. |
| `question` | string | The question. |
| `options` | list of strings | Answer options in the order to show them. |
| `answer_index` | int | Index of the correct option in `options`, counting from 0. |

The [README](../README.md#load-the-data) shows how to read the clips as FLAC bytes and decode them with `soundfile`.
N is the largest number of clips in any row of the set, so it differs between configs. It is 1 in single-clip sets
such as `addressee` and 9 in `dialogue_state`. A few `audio_grounding` rows test a question with no audio at all, so
every audio column in those rows is null.

Each `context` turn has a `role`, its words in `text`, and in `audio` the name of the column it plays, such as
`"audio_1"`. A turn with no clip has `audio` set to null, and a turn that is only a clip has `text` set to `""`.
Every non-null audio column is named by exactly one turn, and the turns name them in column order. To rebuild the
conversation, walk `context` in order and play the named clip after the turn's words. A `diarization` row starts
like this:

```json
[{"role": "user", "text": "Recording of Diego:", "audio": "audio_1"},
 {"role": "user", "text": "Recording of Zara:", "audio": "audio_2"}]
```

## Predictions

A submission is a JSONL file with one line per answered row:

```json
{"id": "addressee/12", "probs": [0.05, 0.02, 0.9, 0.03]}
```

`probs` gives a probability for every option, in the order of `options`, and sums to 1 within 1e-3. A row that is
missing from the file counts as wrong. The `answered` count shows how many rows a model answered.

## Scores

A row is correct when the correct option has the highest probability of all the options. A tie for the highest
probability counts as wrong, so a submission that gives every option the same probability scores 0.

`scripts/score.py` writes one JSON file per submission:

```json
{
  "benchmark": "EARS-bench", "version": "v1.0",
  "ears_bench_accuracy": 0.81, "streaming_accuracy": 0.80,
  "rows": 15218, "answered": 15218, "correct": 12327,
  "accuracy_answered": 0.81, "ece": 0.04, "brier": 0.27,
  "tracks": {"conversation": {"rows": 4269, "answered": 4269, "correct": 3885, "score": 0.91,
                              "accuracy_answered": 0.91, "ece": 0.03, "brier": 0.14}},
  "sets": {"addressee": {"rows": 400, "answered": 400, "correct": 394, "score": 0.985,
                         "accuracy_answered": 0.985, "ece": 0.03, "brier": 0.04}},
  "streaming": {"rows": 911, "correct": 731, "score": 0.80, "mean_over_sets": 0.73,
                "just_before": {"rows": 216, "correct": 168, "score": 0.78},
                "just_after": {"rows": 695, "correct": 563, "score": 0.81},
                "sets": {"turn_taking_answers": {"rows": 219, "correct": 200, "score": 0.913}}}
}
```

The file has an entry for each of the five tracks and each set.

- `ears_bench_accuracy` is the share of all rows of the benchmark that are correct. A row missing from the
  predictions counts as wrong, and every row weighs the same, so larger sets count for more. The leaderboard ranks
  on it.
- `rows`, `answered` and `correct` count the rows of the benchmark, the rows in the predictions file and the
  correct rows.
- `tracks` and `sets` give the same fields for each track and each set. Their `score` is the accuracy over all rows
  of that track or set, so `ears_bench_accuracy` equals `correct` divided by `rows`.
- `accuracy_answered` is the accuracy over the answered rows only.
- `ece` is the expected calibration error over the answered rows. It measures how far the model's confidence is
  from its accuracy. It sorts rows into 10 equal-width bins by their top probability, from (0, 0.1] to (0.9, 1].
  It then averages the gap between each bin's mean top probability and its accuracy, weighted by the bin's share of
  rows. 0 is perfect calibration, and lower is better.
- `brier` is the multiclass Brier score over the answered rows. It is the mean, over rows, of the squared error
  between the probabilities and the correct answer as a one-hot vector. 0 is perfect, and lower is better.
- The top-level `ece` and `brier` pool every answered row of the benchmark, and each track's values pool the
  answered rows of its sets.
- `accuracy_answered`, `ece` and `brier` are `null` when no row is answered. All values are rounded to 6 decimal
  places.
- `streaming_accuracy` is the accuracy over the streaming rows, and `streaming` breaks it down. See below.

## Streaming rows

Many rows are cut from a longer stream of audio, such as a call, at a moment when the correct answer is known. In 16
sets the correct answer changes during the stream: a caller finishes a turn, a speaker starts, a tone ends.
`streaming.jsonl` lists the 911 rows whose audio stops within 0.32 s of such a change. Each line has the row `id`, its
`side` and its `transition`:

```json
{"id": "turn_taking_answers/2", "side": "after", "transition": 14}
```

- `side` is `before` when the audio stops in the 0.32 s before the change, so the correct answer is still the old
  one, and `after` when it stops at the change or in the 0.32 s after it, so the correct answer is the new one.
  `before` rows test that a model does not switch too early, and `after` rows test that it has switched.
- `transition` numbers the changes. Rows with the same number sit on either side of the same change.

Streaming accuracy needs no extra predictions. It is plain accuracy over these rows, using the ordinary predictions
file, and a missing row counts as wrong. In the scores, `streaming` gives `rows`, `correct` and `score` for all of
them, for `just_before` and `just_after` rows, and for each set under `sets`. `mean_over_sets` is the unweighted mean
of the set scores. Some sets have only a few streaming rows, so their set scores are noisy. `streaming` and
`streaming_accuracy` are `null` when the gold has none of the listed rows.
