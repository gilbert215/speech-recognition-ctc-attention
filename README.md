# Speech Transformer ASR

A hybrid CTC/attention encoder-decoder Transformer for automatic speech
recognition: an encoder turns speech features into a hidden representation,
and two heads read off of it — a CTC head predicting a token per encoder
frame, and a Transformer decoder that autoregressively predicts the next
token while attending over the encoder output.

## Overview

The input is a sequence of speech features (e.g. log-mel filterbank frames,
80 per frame). A convolutional subsampling front-end (`Conv2DSubsampling`)
shortens the time axis before the encoder sees it, since full self-attention
over every raw 10ms frame would be both expensive and a harder alignment
problem than necessary. A stack of pre-norm Transformer encoder layers then
builds a contextual representation of the (now shorter) sequence.

Two prediction heads sit on top of the encoder output:

- **CTC head**: a linear layer producing a token distribution per encoder
  frame, trained with CTC loss. This gives a strong, alignment-free training
  signal and tends to make training more stable, especially early on.
- **Attention decoder**: a Transformer decoder that cross-attends into the
  encoder output and autoregressively predicts the next subword token,
  trained with label-smoothed cross-entropy against teacher-forced targets.
  Unlike CTC's per-frame independence assumption, this can model
  longer-range and non-monotonic dependencies in the output sequence.

Training optimizes a weighted sum of both losses (`ctc_weight` controls the
mix) — a standard "hybrid CTC/attention" recipe. At inference time, only the
attention decoder is used for generation (greedy or beam search); CTC is a
training-time auxiliary objective here.

Tokenization is subword-level (5000-token BPE vocabulary), via a
[`tokenizers`](https://github.com/huggingface/tokenizers) BPE tokenizer.

### A note on faithfulness to the original model

The starter notebook this was built from imports its model, dataset, and
training code from a separate course library (`hw4lib`) that wasn't included
in the files I had access to — only the notebook's config and a metadata
dump of the trained model's exact architecture and parameter count were
available. So rather than copying an implementation I didn't have, this
repository is a **from-scratch reconstruction**, written to exactly match
the real model: every layer shape, head count, and feed-forward dimension
here was derived from the architecture string and config in
`model_metadata_2025-12-07_14-33.json`, and the result is verified (see
`tests/test_model.py`) to produce the exact same parameter count —
**27,494,800** — as the originally trained model. The dataset loading code
(directory layout, normalization) is similarly a reasonable, explicitly-
documented reconstruction rather than a copy of `hw4lib`'s actual data
pipeline, since that code wasn't available either.

## Results

| Metric                  | Value          |
|--------------------------|----------------|
| Model size                | ~27.5M parameters |
| Private leaderboard score | **1081.32**    |

This is the raw private-leaderboard score reported by the competition for
the trained model. I'm presenting it as-is rather than guessing at its
exact unit semantics: it doesn't fall in the 0–100 range typical of a
character error rate percentage, so it most likely reflects a different
scoring convention used for this particular competition (e.g. an
un-normalized edit-distance-style metric) — but I don't have the grading
script to confirm precisely. `engine.evaluate` in this repo reports
Character Error Rate (CER) as a percentage, which is the standard metric
for this kind of task and the one used by the test suite/training loop;
just be aware it's not necessarily on the same scale as the leaderboard
number above.

## Project layout

```
.
├── configs/
│   └── default.yaml                  # all hyperparameters
├── src/speech_transformer_asr/
│   ├── config.py                      # typed config loading
│   ├── tokenizer.py                    # H4Tokenizer (wraps a HF `tokenizers` BPE model)
│   ├── dataset.py                       # ASRDataset / ASRTestDataset
│   ├── embedding.py                      # Conv2DSubsampling speech frontend
│   ├── masks.py                           # padding/causal masks, positional encoding
│   ├── sublayers.py                        # pre-norm self-attn/cross-attn/FFN sublayers
│   ├── layers.py                            # encoder/decoder layers built from sublayers
│   ├── model.py                              # EncoderDecoderTransformer
│   ├── decoding.py                            # greedy + beam-search autoregressive decoding
│   ├── engine.py                               # train/eval/predict loops, joint CTC+CE loss
│   ├── optim.py                                 # optimizer/scheduler factories
│   ├── checkpoint.py                             # save/load helpers
│   └── utils.py                                   # seeding, device selection
├── scripts/
│   ├── train.py                       # training entry point
│   └── predict.py                     # inference entry point
└── tests/
    └── test_model.py
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# or, for an editable install of the package itself:
pip install -e .
```

## Data and tokenizer

Point `data.root` (in `configs/default.yaml`, or via `--data-root`) at a
directory with this structure:

```
<root>/
├── train-clean-100/
│   ├── feats/   # *.npy files, one per utterance, shape (T, 80)
│   └── text/    # *.txt files, one transcript per utterance, same ordering
├── dev-clean/
│   ├── feats/
│   └── text/
└── test-clean/
    └── feats/
```

You'll also need a `tokenizers`-format BPE tokenizer JSON (`tokenizer.path`
in the config) defining `<sos>`, `<eos>`, and `<pad>` special tokens —
trained on your transcript corpus. `tokenizer.train_toy_tokenizer` can build
a small one for experimentation/tests, but for real training you should
train a 5000-token BPE tokenizer on your actual training transcripts.

This repository does not include or download any dataset or tokenizer.

## Training

```bash
python scripts/train.py --config configs/default.yaml \
    --data-root /path/to/data --tokenizer-path /path/to/tokenizer.json
```

Each epoch trains on `data.train_partition`, then validates on
`data.val_partition` (joint CTC+CE loss, plus Character Error Rate via
greedy or beam decoding per `recognition.beam_width`). Checkpoints go to
`training.checkpoint_dir`: `last.pth` every epoch, plus `best_model.pth`
whenever validation CER improves.

### Optional experiment tracking

To log metrics with Weights & Biases, set `training.use_wandb: true` in the
config and export your API key as an environment variable — it is never
read from a config file or committed to the repo:

```bash
export WANDB_API_KEY=your_key_here
python scripts/train.py --config configs/default.yaml
```

## Inference

```bash
python scripts/predict.py --checkpoint checkpoints/best_model.pth \
    --data-root /path/to/data --tokenizer-path /path/to/tokenizer.json \
    --output predictions.csv
```

Writes a CSV with `index,transcription` columns: one decoded transcript per
test utterance. Decoding uses `recognition.beam_width` from the config
(1 = greedy).

## Tests

```bash
pytest tests/
```

Covers: an exact parameter-count check (27,494,800) against the real
trained checkpoint this architecture was reconstructed from, encoder/decoder
forward-pass shapes, convolutional time-subsampling, padding/causal masks,
tokenizer round-tripping, greedy and beam-search decoding, and the
optimizer/scheduler factories (including the linear warmup phase).
