![EARS-bench: every answer requires sound](site/header.png)

# EARS-bench

EARS-bench (Every Answer Requires Sound) asks audio models 15,218 multiple-choice questions about phone calls,
meetings, music and other sounds. For each question the model hears one or more clips and gives a probability for
every option. A row counts as correct when the correct option has a higher probability than every other option.

The dataset is on Hugging Face at [`PolyAI/EARS-bench`](https://huggingface.co/datasets/PolyAI/EARS-bench). The
[leaderboard page](https://polyai-ldn.github.io/EARS-bench/) has the full leaderboard and plays example questions.

## Leaderboard

EARS-bench accuracy is the share of all 15,218 questions a model answers correctly, from 0 to 1, and higher is
better. A model that picks an option at random scores 0.359. Streaming accuracy covers the 911 questions whose audio
stops within 0.32 s of a change in the correct answer. The other columns are the accuracy on each track. The best
score in each column is bold.

At launch, PolyAI ran every model in the table, and [`RESULTS.md`](RESULTS.md) says how under Notes.

Type says what kind of model each row is. In a "Speech recognition then LLM" row, the LLM reads a transcript of each
clip and never hears the audio.

<!-- leaderboard:start -->
| # | Model | Organisation | Type | EARS-bench accuracy | Streaming accuracy | Conversation dynamics | Speakers | Delivery | Sound and signal | Spoken content |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | [Dialog-DCN-1-30B-A3B](https://huggingface.co/PolyAI/Dialog-DCN-1-30B-A3B-W4A16) | PolyAI | Decision model | **0.911** | 0.892 | **0.933** | **0.911** | **0.963** | **0.829** | 0.937 |
| 2 | [Dialog-DCN-1-7B](https://huggingface.co/PolyAI/Dialog-DCN-1-7B-W4A16) | PolyAI | Decision model | 0.890 | **0.897** | 0.925 | 0.872 | 0.956 | 0.811 | 0.905 |
| 3 | [Dialog-DCN-1-1.7B](https://huggingface.co/PolyAI/Dialog-DCN-1-1.7B) | PolyAI | Decision model | 0.881 | 0.887 | 0.916 | 0.880 | 0.958 | 0.793 | 0.889 |
| 4 | [Dialog-DCN-1-E4B](https://huggingface.co/PolyAI/Dialog-DCN-1-E4B-W4A16) | PolyAI | Decision model | 0.877 | 0.867 | 0.913 | 0.845 | 0.958 | 0.775 | 0.912 |
| 5 | [GPT-6.3 Astra](https://openai.com/index/introducing-gpt-6-3-astra/) | OpenAI | Chat model, reasoning on | 0.855 | 0.721 | 0.869 | 0.840 | 0.792 | 0.753 | **0.945** |
| 6 | [Gemini Decision 2](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) | Google | Decision API | 0.695 | 0.569 | 0.683 | 0.615 | 0.626 | 0.541 | 0.894 |
| 7 | [Realtime1-Mini](https://huggingface.co/fishaudio/realtime1-mini-thinker) | Fish Audio | Speech-to-speech | 0.674 | 0.569 | 0.621 | 0.595 | 0.682 | 0.589 | 0.837 |
| 8 | [Dialog-RSN-1](https://poly.ai/dialog-rsn-1) | PolyAI | Speech-to-speech | 0.639 | 0.639 | 0.662 | 0.569 | 0.617 | 0.522 | 0.754 |
| 9 | [gpt-realtime-2.1](https://developers.openai.com/api/docs/models/gpt-realtime-2.1) | OpenAI | Speech-to-speech | 0.629 | 0.494 | 0.587 | 0.534 | 0.521 | 0.501 | 0.856 |
| 10 | [Decibel-30B-A3B](https://huggingface.co/decagon-ai/Decibel-30B-A3B-v0) | Decagon | Decision model | 0.624 | 0.465 | 0.548 | 0.555 | 0.641 | 0.579 | 0.771 |
| 11 | [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | Qwen | Chat model, reasoning off | 0.615 | 0.496 | 0.571 | 0.542 | 0.596 | 0.526 | 0.775 |
| 12 | [DuplexJev v2.0 (27B)](https://huggingface.co/adventists-ai/DuplexJev-27B) | Adventists.ai | Decision model | 0.600 | 0.570 | 0.591 | 0.524 | 0.739 | 0.396 | 0.771 |
| 13 | [Clef-Omni](https://huggingface.co/Cloudflare/clef-omni) | Cloudflare | Decision model | 0.600 | 0.438 | 0.564 | 0.529 | 0.548 | 0.542 | 0.736 |
| 14 | [gpt-4o-transcribe and gpt-6-sol](https://developers.openai.com/api/docs/models) | OpenAI | Speech recognition then LLM | 0.598 | 0.519 | 0.613 | 0.507 | 0.443 | 0.379 | 0.845 |
| 15 | [Gemini Decision 1](https://ai.google.dev/) | Google | Decision API | 0.583 | 0.491 | 0.543 | 0.491 | 0.604 | 0.457 | 0.769 |
| 16 | [Smaug-Decisions](https://huggingface.co/abacusai/Smaug-Decisions) | Abacus.AI | Decision model | 0.574 | 0.577 | 0.622 | 0.457 | 0.498 | 0.442 | 0.718 |
| 17 | [shlv/AudioJev](https://huggingface.co/shlv/AudioJev) | shlv | Decision model | 0.548 | 0.516 | 0.526 | 0.505 | 0.511 | 0.498 | 0.644 |
| 18 | [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) | Qwen | Chat model, reasoning off | 0.539 | 0.467 | 0.497 | 0.461 | 0.465 | 0.505 | 0.675 |
| 19 | [SOV-Omni-1-Mini](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) | Salesforce | Chat model, reasoning off | 0.527 | 0.454 | 0.526 | 0.464 | 0.400 | 0.355 | 0.733 |
| 20 | [Grok Voice](https://docs.x.ai/developers/models/voice-agent-api) | xAI | Speech-to-speech | 0.518 | 0.425 | 0.504 | 0.432 | 0.422 | 0.373 | 0.723 |
| 21 | [Gemma 4 E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | Google | Chat model, reasoning off | 0.502 | 0.412 | 0.436 | 0.432 | 0.447 | 0.396 | 0.705 |
| 22 | [Qwen-Audio-Jev 35B](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev) | FunAudioLLM | Decision model | 0.494 | 0.380 | 0.454 | 0.468 | 0.530 | 0.469 | 0.558 |
| 23 | [Qwen-Audio-Jev 0.8B](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) | FunAudioLLM | Decision model | 0.447 | 0.353 | 0.397 | 0.425 | 0.504 | 0.446 | 0.498 |
| 24 | [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Qwen | Chat model, reasoning off | 0.409 | 0.344 | 0.355 | 0.411 | 0.410 | 0.390 | 0.477 |
<!-- leaderboard:end -->

[`RESULTS.md`](RESULTS.md) has every model's calibration scores and its score on each of the 38 sets.
`scripts/build_leaderboard.py` writes the table above, so edits by hand are overwritten.

## Why we built it

We built it because audio decision models are proving useful in voice agents, where a model answers questions about a
call while the call is still going on. The public audio benchmarks don't test that. They mostly play one short clip
and ask one question about it once the clip has ended. None we could find asks a question partway through, which is
how a voice agent uses a model, deciding before the caller has finished.

Those benchmarks also don't necessarily test whether a model listens, or only follows the words. And they leave out
many of the decisions an agent makes on a call, such as whether the caller has finished their turn, who they are
talking to, which key a phone menu wants, or whether a spelled code was read back correctly.

The questions are in 38 sets, grouped into five tracks: conversation dynamics (10 sets), spoken content (11), sound and
signal (8), speakers (6) and delivery (3). Some sets test practical voice-agent tasks. Others are listening tests that
a model can't pass from the words alone, such as comparing how two takes of the same sentence were said. For 911 of
the questions, the clip stops partway through and the right answer is the one that holds at that moment. We report
accuracy on those as a separate streaming score.

## Example questions

The [leaderboard page](https://polyai-ldn.github.io/EARS-bench/#examples) plays six example questions with their
clips, options and answers. Two of them are the same call cut 1.9 s apart, and the correct answer changes from "still
speaking" to "finished". The [dataset viewer](https://huggingface.co/datasets/PolyAI/EARS-bench) on Hugging Face plays
the clips of every row.

## Tracks

We group the 38 sets into five tracks by what the model has to hear. [`sets.yaml`](sets.yaml) lists every set with
its track, metric and a one-line description.

| Track | Sets | What the questions ask about |
|---|---|---|
| Conversation dynamics | 10 | Turn-taking, who the caller is talking to, gaps and overlaps, telephony tones, phone menus, the agent's own voice echoing back, and what a caller wants before they finish |
| Speakers | 6 | Diarization, speaker identity, which voice said which words, and whether a voice is real or synthetic |
| Delivery | 3 | How the words are said, such as stress, intonation, emotion, whispering and speaking rate |
| Sound and signal | 8 | Sound events, timing and counts, comparisons between two clips, changes within a recording, and music |
| Spoken content | 11 | Keywords, spelled codes, reasoning over long calls, tracking a form-filling call, judging an agent's reply, answering from the audio alone, speech in other languages, and mistakes in synthesised speech |

## Load the data

The dataset is on Hugging Face at [`PolyAI/EARS-bench`](https://huggingface.co/datasets/PolyAI/EARS-bench). Each set
is a config with a single `test` split. The clips are FLAC files. This example loads every set into a dict keyed by
set name, keeps the clips as bytes and decodes them with `soundfile`:

```bash
pip install datasets soundfile
```

```python
import io

import datasets
import soundfile as sf


def load_set(name):
    # Keep each clip as FLAC bytes, so datasets does not try to decode it with torchcodec.
    ds = datasets.load_dataset("PolyAI/EARS-bench", name, split="test")
    for column in ds.column_names:
        if column.startswith("audio_"):
            ds = ds.cast_column(column, datasets.Audio(decode=False))
    return ds


sets = {name: load_set(name) for name in datasets.get_dataset_config_names("PolyAI/EARS-bench")}

row = sets["addressee"][0]
print(row["question"], row["options"])
for turn in row["context"]:
    print(turn["role"], turn["text"], turn["audio"])  # turn["audio"] names a column such as "audio_1", or is None
    if turn["audio"]:
        array, sampling_rate = sf.read(io.BytesIO(row[turn["audio"]]["bytes"]), dtype="float32")
        print(array.shape, sampling_rate)  # a mono float32 array at 16000 Hz
```

Recent versions of `datasets` decode audio with `torchcodec` by default, which needs PyTorch and the FFmpeg system
libraries. The `decode=False` cast avoids both.

The clips are in the columns `audio_1`, `audio_2` and so on, and each `context` turn names the column it plays.
[`docs/FORMAT.md`](docs/FORMAT.md) describes every field of a row.

## Run a baseline in 5 minutes

[`examples/baseline.py`](examples/baseline.py) loads every set from Hugging Face and writes predictions for a
baseline that uses no model. It also writes the correct answers to `gold.jsonl`, so the scorer then runs offline:

```bash
pip install -r scripts/requirements.txt datasets
python examples/baseline.py --baseline first --out predictions.jsonl --gold-out gold.jsonl
python scripts/score.py --predictions predictions.jsonl --gold gold.jsonl --out scores.json
```

The `first` baseline always picks the first option, and it scores 0.382. The `random` baseline picks one option at
random, seeded with `--seed`. The `uniform` baseline gives every option the same probability, and it scores 0 because
a tie for the highest probability counts as wrong. To run your own model, replace the `predict()` function in the
script.

## Score your model

Write one JSON line for each row your model answers, with the row id and a probability for every option. The
format is in [`docs/FORMAT.md`](docs/FORMAT.md). Then score the file against the gold answers:

```bash
python scripts/score.py --predictions preds.jsonl --gold gold.jsonl --out scores.json
```

`--gold gold.jsonl` reads the answers that `examples/baseline.py` wrote, so scoring needs no network. Pass
`--gold hf:PolyAI/EARS-bench` to read them from Hugging Face instead.

The leaderboard ranks models by EARS-bench accuracy, the share of all 15,218 rows that the model answers correctly. A
row missing from the predictions file counts as wrong. Every row counts the same, so a set with 500 rows weighs more
than a set with 218. The leaderboard also shows a score for each of the five tracks, the accuracy over that track's
rows, to help tell apart two models with a similar headline. `scores.json` also gives each set's accuracy, its
accuracy over the answered rows only and how many rows the model answered.

The scorer reports two more measures over the answered rows, for the whole benchmark, each track and each set. The
expected calibration error (ECE) measures how far the model's confidence is from its accuracy. The Brier score is the
mean squared error of the probabilities against the correct answer. For both, 0 is perfect and lower is better.
Neither changes the ranking.

The leaderboard also shows streaming accuracy: the accuracy over the 911 rows whose audio stops within 0.32 s of a
change in the correct answer, such as the moment a caller finishes speaking. It tests whether a model answers at the
right moment, and it needs no extra predictions. [`docs/FORMAT.md`](docs/FORMAT.md#streaming-rows) lists how these
rows are chosen. It does not change the ranking.

## Submit to the leaderboard

Open a pull request that adds your predictions and a short description of the model.
[`SUBMITTING.md`](SUBMITTING.md) gives the steps.

## How we built it

The speech is synthetic or comes from public recordings. The synthetic speech comes from the Gemini and Cartesia text-
to-speech services and from Qwen3-TTS. Every business and caller in its scripts is invented. The recorded speech comes
from public corpora such as AMI, LibriSpeech, VCTK, VoxPopuli, MLS and FLEURS.

The other sounds come from FSD50K, Clotho, NSynth and the Free Music Archive. We generated the tones, keypad
presses, Morse code and some of the music in code. The
[dataset card](https://huggingface.co/datasets/PolyAI/EARS-bench#sources-and-licences) lists every source and its
licence.

Many rows are cut from a longer call or recording at a moment when the correct answer is known. In 16 sets the answer
changes as the audio goes on, for example when a caller finishes a turn. The 911 streaming rows stop within 0.32 s of
such a change.

We reviewed the rows before the release. The review moved the answer of 55 rows, dropped 191 rows and edited the
text of 832.

## Licence

The code in this repository is under the [Apache License 2.0](LICENSE).

The EARS-bench data on Hugging Face is under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which
allows non-commercial use with credit. Each clip also keeps the licence of the corpus it came from. The
[dataset card](https://huggingface.co/datasets/PolyAI/EARS-bench#sources-and-licences) lists those licences, and its
`CREDITS.csv` credits each clip that needs it.

## Citation

If you use EARS-bench, please cite this repository.

```bibtex
@misc{earsbench2026,
  title        = {{EARS-bench}: Every Answer Requires Sound},
  author       = {{PolyAI}},
  year         = {2026},
  howpublished = {\url{https://github.com/PolyAI-LDN/EARS-bench}},
  note         = {Version 1.0}
}
```
