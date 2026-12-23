# Models

This document covers the two models, how to train them (BERT checkpoints and resume included), the artifact format, the weights on the Hugging Face Hub, and the results. For an overview of the project, see the [README](../README.md). The data they are trained on is in [`data.md`](data.md), their automatic retraining in [`retraining.md`](retraining.md).

## Modules

```
tag_suggest/
  metrics.py           precision@k, recall@k, micro and macro F1
  training.py          train + evaluate + save an artifact, shared by tag-suggest-train and tag-suggest-retrain
  hub.py               publish / download the artifacts on the HF Hub, read / write models.lock.json (ADR-0003)
  models/
    classic.py         classic model, two profiles: lab 1 (dense, 50 tags) and retraining (sparse, ADR-0017)
    linear.py          SparseLogisticOvR: one-vs-rest logistic regression with sparse coefficients, for a large vocabulary
    bert.py            BERT model (same interface: fit / suggest(titles, k)), lab 1 and retraining settings, ONNX export call
    onnx_export.py     export of a trained DistilBERT to a `bert-onnx` artifact: ONNX, then int8 quantization
    onnx_bert.py       BERT served from ONNX, without torch (onnxruntime and tokenizers only)
    artifact.py        artifact format (manifest) and common loader load_artifact (ADR-0007)
    checkpoints.py     BERT training checkpoints (last / best) and resume (ADR-0008)
  cli/
    train.py           tag-suggest-train
    predict.py         tag-suggest-predict
```

`models/linear.py` is written into `model.joblib` by name: do not move it without retraining.

## The two models

Both have the same interface, `fit` and `suggest(titles, k)`, and are scored with the same functions of `metrics.py` on the same test posts.

### Classic: TF-IDF + logistic regression

TF-IDF on words and character n-grams, then one-vs-rest logistic regression (ADR-0001). Two profiles of the same code (`classic.Profile`):

- **Lab 1**: dense coefficients, 50 tags, `C` chosen on the validation set (`C` = 10).
- **Retraining** (`ClassicSuggester.for_retraining`, ADR-0017), used as soon as the dataset has a vocabulary drawn from the data: rare features dropped (words or pairs seen in fewer than 2 titles, character n-grams in fewer than 5), `C` chosen in {1, 4}, and the classifier is `SparseLogisticOvR` (one logistic regression per tag, only its 5,000 largest weights kept, 32-bit floats in a sparse matrix). With 1,790 tags it peaks at about 250 MB on Windows and 271 to 281 MB on Linux, under its 300 MB limit. Training uses half of the cores, 6 processes at most (`tag-suggest-retrain --jobs N`), and takes a few minutes.

### BERT

Full fine-tuning of a pretrained encoder with a multi-label head (sigmoid + BCE, ADR-0002). Two settings of the same code (`bert.Hyperparameters`):

- **Lab 1**: `bert-base-uncased`, 50 tags, up to 20 epochs (epoch 14 selected on validation), served by torch (artifact type `bert`, `save_pretrained` files, 438 MB).
- **Retraining** (`RETRAINING_HYPERPARAMETERS`), used as soon as the dataset has a vocabulary drawn from the data: `distilbert-base-uncased` on the whole vocabulary (about 1,790 tags), 6 epochs, titles grouped by length (each batch padded to its own longest title, which is most of the CPU training time), head started from the tag frequencies, best epoch chosen on validation micro-F1. Estimated at about 2.5 hours on a GitHub Actions runner (CPU), from 50 steps timed on a runner with dummy data; not measured on a full training yet.

The retrained DistilBERT is then exported to **ONNX, quantized to int8** (`models/onnx_export.py`): per-channel, on 7 bits (`reduce_range`), because the onnxruntime defaults lose more than one point of historical micro-F1. The intermediate fp32 model is checked against torch's logits before quantization. The artifact type is `bert-onnx` (`models/onnx_bert.py`): about 66 MB, served with `onnxruntime` and `tokenizers` **without torch**, about 150 MB of memory (146 to 153 MB measured on Linux, limit 180 MB).

- The weights are in their own file, `model.onnx.data`, which the system maps into memory instead of copying.
- Titles are processed 4 at a time, whatever the caller (bigger chunks go over the 512 MB of the service).
- The model metadata holds the maximal title length in tokens and a fingerprint of the vocabulary: a model paired with another vocabulary is refused at load time.
- onnxruntime telemetry is turned off.

The metrics of a `bert-onnx` artifact are those of the ONNX model, read back as in production, not those of the torch model it comes from. The old torch `bert` artifact still loads.

**Status**: a first DistilBERT (`bert-onnx`, 1,790 tags) came from the retraining workflow on 2026-12-22, was published and pinned by pull request #43 (weights `fe04c1ba`), and is served on Render next to the classic model. The lab 1 `bert-base-uncased` (torch, 50 tags) stays in the history of the weights repo ([`retraining.md`](retraining.md)).

## Results

**Lab 1** (386 test posts, same seed, 50 tags, top-3 tags):

| Model | precision@3 | recall@3 | F1 micro | F1 macro |
|---|---|---|---|---|
| Classic | **0.342** | **0.718** | **0.457** | **0.468** |
| BERT | 0.335 | 0.703 | 0.448 | 0.389 |

The classic model is slightly better on every metric, and clearly better on F1 macro, which reflects the rarer tags. With only about 3,000 very short training titles, character n-grams capture technical tokens well (`c#`, `.net`, `asp.net-mvc`). BERT needs more data to learn 50 infrequent tags.

Example, for the title "How to declare a variable in python":

```
Classic : python 0.977   php 0.025      regex 0.008
BERT    : python 0.925   string 0.025   c 0.016
```

**Retrained classic model** (2026-12-20, 1,790 tags, accepted and served), against the lab 1 classic model, both scored against the tags of the new vocabulary:

| Test set | Posts | precision@3 | recall@3 | F1 micro | F1 micro of the lab model |
|---|--:|--:|--:|--:|--:|
| Historical | 386 | 0.434 | 0.608 | **0.492** | 0.387 |
| Recent | 1,904 | 0.359 | 0.502 | **0.411** | 0.138 |

The lab model cannot find the tags it does not know. Restricted to its 50 tags (an informative table of the retraining), the new model still gains: historical 0.475 against 0.457, recent 0.438 against 0.307 (1,060 recent posts have one of these tags). The macro F1 is an average over every tag of the vocabulary: do not compare it between two vocabularies. Every retraining is in [`historique-modeles.md`](historique-modeles.md).

## Training

From the repository root:

```bash
# Lab 1: train on the CSV (80/10/10 split), evaluate on the test set, save to lab1/artifacts/<model>/
uv run tag-suggest-train --model classic     # about 15 s on CPU
uv run tag-suggest-train --model bert        # bert-base-uncased, about 13 min on an RTX 4060

# On a prepared dataset (data.md): retraining profile, evaluation on the historical test
uv run tag-suggest-train --model classic --dataset data/dataset --output /some/folder
uv run tag-suggest-train --model bert --dataset data/dataset --output /some/folder   # DistilBERT, bert-onnx artifact

# Suggest tags for a title
uv run tag-suggest-predict --model classic "How to declare a variable in python"
uv run tag-suggest-predict --model bert -k 5 "How to declare a variable in python"
```

Options of `tag-suggest-train`: `--model {classic,bert}` (required), `--data CSV` or `--dataset DIR` (exclusive), `--vocabulary-size` and `--seed` (CSV only, defaults 50 and 42; refused with `--dataset`, whose dataset has its own), `--output` (default `lab1/artifacts/<model>/`, overwritten), `--resume` and `--checkpoints-dir` (BERT only, below). With `--dataset`, the evaluation uses the historical test and, when the dataset has one, the recent test (in `metrics.json`, see below); the dataset fingerprint is noted in the manifest (`data_revision`).

`tag-suggest-retrain` uses the same training code ([`retraining.md`](retraining.md)).

### Resuming a BERT training

At the end of each epoch `tag-suggest-train --model bert` writes two checkpoints (ADR-0008) to `checkpoints/bert/` (change it with `--checkpoints-dir`):

- `last.pt`: everything needed to resume exactly where the training stopped (weights, AdamW and scheduler state, epoch, random states including the DataLoader's, validation history), written atomically;
- `best.pt`: the weights of the epoch with the best validation micro-F1. The final artifact is produced from this one.

After an interruption, run the same command with `--resume`:

```bash
uv run tag-suggest-train --model bert --resume
```

The resumed training gives the same weights as an uninterrupted one (up to GPU numerical noise). A resume is refused (`CheckpointError`, with a message listing the differences) if the hyperparameters, the tag vocabulary, the seed or the data changed since the checkpoint. Without `--resume`, a new training starts from scratch and overwrites the existing checkpoints. If there is no checkpoint yet, `--resume` simply starts from the beginning. The classic model has no checkpoints.

Checkpoints are not artifacts: they are ignored by Git (`.gitignore`) and by Docker (`.dockerignore`), and are never served. `tag-suggest-retrain` writes its own into its work folder and does not resume them.

## Artifacts

An artifact folder (ADR-0007) holds:

- `manifest.json`: format version, model type (`classic`, `bert` or `bert-onnx`), tag vocabulary, library versions, training date, Git commit, and `data_revision` (optional: fingerprint of the training dataset; absent from the artifacts trained on the lab CSV, which still load);
- the model: `model.joblib` (the scikit-learn pipeline only) for `classic`, `save_pretrained` files (safetensors, tokenizer) for `bert`, `model.onnx`, `model.onnx.data` and `tokenizer.json` for `bert-onnx`;
- `metrics.json`: the test metrics and the selected hyperparameters. Its top-level keys are the historical test (the lab 1 test set); the recent test, when the dataset has one, is in a separate object, `recent_test` (the four metrics and `n_test`). `GET /api/models` serves the file as it is (`recent_test` included), and the interface table reads the top-level keys only;
- `test_post_ids.json`: the test-set posts, to check that every model is evaluated on the same posts.

`load_artifact(folder)` is the common loader; it raises `ArtifactError` if the artifact is inconsistent. The API, the interface and the image read the vocabulary from the manifest: a new vocabulary needs no code change.

`lab1/artifacts/` is not tracked by Git (ADR-0016): the folder only exists after `tag-suggest-download` or `tag-suggest-train`, and a retraining cannot push weights to Git. The old weights remain in the Git LFS history of the repository (not needed any more); the LFS rules of `.gitattributes` (`*.safetensors`, `*.joblib`, `*.onnx`, `*.onnx.data`) are kept for that history and as a safeguard.

## Weights on the Hub

The weights are published on a **public** model repo of the Hugging Face Hub (ADR-0003), one folder per model (`classic/`, `bert/`), with a model card (`README.md`) written by the retraining from the history.

`models.lock.json`, at the repository root, pins what the code deploys: the `repo_id` of the model repo (`ENISSAY3934/tag-suggest-models`) and the `revision` (commit sha) of the weights. It also pins the retraining dataset (`dataset_repo_id`, `dataset_revision`, see [`data.md`](data.md#the-dataset-on-the-hub)). The weights commands, the CI, the deploy workflow and the image build read `repo_id` and `revision` only, without a token, whether the dataset fields are absent, `null` or set. Pinning the dataset still changes the file, so the weights layer of the image is rebuilt once. `tag_suggest.hub.pinned_revision()` returns the pinned revision in Python.

```bash
uv run tag-suggest-download                    # classic/ and bert/ at the pinned revision -> lab1/artifacts/
uv run tag-suggest-download --model classic --dest /some/folder
```

`tag-suggest-download [--model classic|bert] [--dest DIR]` downloads both model folders (or only the chosen ones, repeatable) at the pinned revision, with no token, no Git LFS and no CSV. It fails with "aucune révision épinglée" while `revision` is empty. The Docker image downloads the same revision at build time (`docker/download_weights.py`, same logic without importing the package, so the weights layer does not depend on the code).

### Publishing by hand

The retraining publishes and pins by itself, in a pull request ([`retraining.md`](retraining.md)). To publish an artifact trained by hand:

```bash
uv run tag-suggest-publish --model classic --pin   # validates lab1/artifacts/classic with load_artifact, uploads classic/, prints the revision
git diff models.lock.json                          # then commit the new revision
```

`tag-suggest-publish` refuses an artifact that `load_artifact` rejects, and replaces the model folder on the Hub entirely (so a `bert-onnx` published over the old `bert` does not keep `model.safetensors`). It uses your own Hub token (`HF_TOKEN` or `hf auth login`), never one stored in the repository. Without `--pin` it only prints the revision; `--pin` writes the weights fields only.

> **Known defect, not fixed.** `tag-suggest-publish` commits on the **head** of the weights repo, not on the pinned revision. The head can hold a model published by a retraining pull request that was closed without merge. The new revision then contains that model too, and `--pin` would pin it. Before publishing by hand, check that no retraining pull request is open and that the head of the weights repo is the pinned revision; otherwise prefer the retraining, whose publication (`hub.publish_models`) always starts from the pinned revision.

One-time setup, by the repository owner (the code never creates the repo):

1. create a **public** model repo on huggingface.co with the name written in `models.lock.json` (or change `repo_id` there);
2. `uv run hf auth login` (a token with write access to that repo), or set `HF_TOKEN`;
3. run `tag-suggest-publish --model classic` and `--model bert` once, with `--pin` on the last one (each publication is a commit, and the last one contains both folders);
4. commit `models.lock.json`.
