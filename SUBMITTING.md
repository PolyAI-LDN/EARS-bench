# Submitting a model

You add a model to the EARS-bench leaderboard by opening a pull request with its predictions. A CI check validates
the predictions and scores them. A PolyAI maintainer then reviews the pull request and merges it. We don't rerun
submitted models, so every score on the leaderboard is self-reported.

## 1. Write the predictions

Run your model on every set of [`PolyAI/EARS-bench`](https://huggingface.co/datasets/PolyAI/EARS-bench). For each
row it answers, write one JSON line with the row id and a probability for every option, in the order of `options`:

```json
{"id": "addressee/12", "probs": [0.05, 0.02, 0.9, 0.03]}
```

The probabilities must sum to 1 within 1e-3. A row is correct only when the correct option has a higher probability
than every other option, so a tie for the highest probability counts as wrong. Leave out the rows your model can't
take, such as rows with more than one clip. A missing row counts as wrong, and the leaderboard shows how many rows
you answered.
[`docs/FORMAT.md`](docs/FORMAT.md) defines the row and prediction formats.

## 2. Add a submission directory

Pick a slug for your model from lowercase letters, digits and hyphens, such as `my-audio-model-8b`. Then add two
files to `submissions/<model-slug>/`:

```
submissions/<model-slug>/
  predictions.jsonl
  meta.yaml
```

`meta.yaml` describes the model. It needs all of these fields:

```yaml
name: My Audio Model 8B          # shown on the leaderboard
organisation: Example Lab
type: Decision model             # the kind of model, shown on the leaderboard (see below)
url: https://huggingface.co/example-lab/my-audio-model-8b
open_weights: true               # true if anyone can download the weights
parameters: "8B"                 # a string such as "8B", or "unknown"
audio_limit_s: 30                # longest audio the model was given, in seconds, or null for no limit
multi_clip: false                # true if the model took rows with more than one clip
notes: One clip per question, last 30 s of audio.
```

For `type`, use one of the leaderboard's labels where one fits:

- `Decision model`: an audio model built to answer a question about audio with a choice.
- `Decision API`: a hosted API that does the same.
- `Chat model, reasoning off` or `Chat model, reasoning on`: a general audio chat model, prompted for a choice.
- `Speech-to-speech`: a model that listens and speaks, asked for a choice through a tool call or text.
- `Speech recognition then LLM`: a cascade in which a text model reads a transcript and never hears the audio.

Use `notes` to say how you ran the model, such as how you cropped long audio or which prompt you used.

## 3. Check and score locally

Install the requirements, write the gold answers and check the submission:

```bash
pip install -r scripts/requirements.txt datasets
python examples/baseline.py --out baseline_predictions.jsonl --gold-out gold.jsonl
python scripts/check_submission.py submissions/<model-slug> --gold gold.jsonl
```

`examples/baseline.py` loads every set from Hugging Face and writes the correct answers to `gold.jsonl`. It also
writes predictions for a baseline that uses no model, which you can ignore. `--gold gold.jsonl` makes the check
read the answers from that file, so it runs offline. Without `--gold`, the check reads them from Hugging Face.

To see your scores, run the scorer on your predictions with the same gold file:

```bash
python scripts/score.py --predictions submissions/<model-slug>/predictions.jsonl \
    --gold gold.jsonl --out scores.json
```

The leaderboard ranks models by `ears_bench_accuracy` in `scores.json`, the accuracy over all rows of the benchmark.
[`docs/FORMAT.md`](docs/FORMAT.md#scores) defines it and every other field.

## 4. Open a pull request

Open a pull request against `main` that adds only your submission directory. Don't commit `results/` or
`RESULTS.md`, because CI writes those. The CI check validates your files, scores them and shows the new
leaderboard in the job summary. A PolyAI maintainer reviews the pull request and merges it. CI then rebuilds the
results and the [leaderboard page](https://polyai-ldn.github.io/EARS-bench/).

To update a submission, open a new pull request that changes the files in its directory.
