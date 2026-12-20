# poc-to-prod

Labs for the *poc-to-prod* course, one folder per lab.

- **Student**: GHARBI Yassine
- **Teacher**: DESCHAMPS Guillaume

## Lab 1: Stack Overflow tag suggestion

**Live demo**: <https://tag-suggest.onrender.com> (API docs: <https://tag-suggest.onrender.com/api/docs>). It serves the classic model only, on Render's free plan: after a period of inactivity, the first request can take a minute or so.

Given the **title** of a Stack Overflow question, the model suggests the **3 most likely tags**, each with a score. The lab compares two NLP models:

| | Model | Kind |
|---|---|---|
| Classic | TF-IDF (words + character n-grams) + one-vs-rest logistic regression | machine learning |
| BERT | Fine-tuned `bert-base-uncased` with a multi-label head (sigmoid + BCE) | deep learning |

### Results

Both models are evaluated on the same test set (386 posts, same seed), using the top-3 suggested tags:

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

### Data and problem setup

- `lab1/stackoverflow_posts.csv`: about 4,600 posts in long format (one row per post and tag). The exploration is in `lab1/eda.ipynb`.
- The task is **multi-label**: each post has 1 to 5 tags. The tag vocabulary of the lab is the **50 most frequent tags** (the retraining uses a much larger one, see "Retraining the classic model").
- Posts with no tag in the vocabulary are excluded, which keeps 83.5% of posts. In the kept posts, out-of-vocabulary tags are ignored.
- The data is split 80/10/10 by post (3,077 / 384 / 386), with the same seed for both models.
- Hyperparameters are chosen on the validation set: `C` = 10 for the classic model, and epoch 14 of 20 for BERT.

The full specification is in [`lab1/task`](lab1/task), the model choices in [`docs/adr/`](docs/adr/) and the domain vocabulary in [`GLOSSARY.md`](GLOSSARY.md). These documents are in French.

### Layout

```
tag_suggest/              the single Python package (ADR-0006)
  data.py                 CSV loading, grouping by post, tag vocabulary (top-K or minimum count), split
  metrics.py              precision@k, recall@k, micro and macro F1
  prepare.py              retraining dataset: sources -> common format -> train / validation / historical and recent tests (ADR-0016)
  stackexchange.py        collection of posts through the Stack Exchange API (resumable, frozen recent test)
  training.py             train + evaluate + save an artifact, shared by tag-suggest-train and tag-suggest-retrain
  acceptance.py           acceptance threshold of a new model: a pure decision (ADR-0016)
  memory.py               peak memory of the classic model in a fresh process (no extra dependency)
  history.py              append-only reading / writing of metrics-history.jsonl
  history_report.py       docs/historique-modeles.md, the readable history, drawn from metrics-history.jsonl
  retrain.py              compare the retrained classic model with the published one: scores, decision, tables, history line
  release.py              publish the accepted model (Hub, pin, history) then commit, push and open the pull request
  model_card.py           the model card of the weights repo on the Hub, drawn from the history
  gitflow.py              the real git: the guard (clean files, base branch), a new branch, a commit of those files only, the push
  pullrequest.py          the GitHub CLI `gh`: the only module that calls it
  paths.py                default paths (CSV, artifacts, dataset, history), relative to the repository root
  hub.py                  publish / download the artifacts on the HF Hub, and read / write models.lock.json (ADR-0003)
  dataset_hub.py          tag-suggest-dataset: publish / download the retraining dataset in a private dataset repo of the Hub (ADR-0016)
  models/
    classic.py            classic model
    linear.py             one-vs-rest logistic regression with sparse coefficients, for a large vocabulary (ADR-0017)
    bert.py               BERT model (same interface: fit / suggest(titles, k))
    artifact.py           artifact format (manifest) and common loader load_artifact (ADR-0007)
    checkpoints.py        BERT training checkpoints (last / best) and resume (ADR-0008)
  cli/
    train.py              tag-suggest-train: training, test evaluation, saving
    prepare.py            tag-suggest-prepare: builds the retraining dataset in data/dataset/
    collect.py            tag-suggest-collect: collects posts from the Stack Exchange API, freezes the recent test
    retrain.py            tag-suggest-retrain: retrains the classic model, compares it with the published one, decides, publishes it and opens the pull request
    predict.py            tag-suggest-predict: tag suggestion for one title
  api/
    app.py                FastAPI app (create_app, routes under /api), tag-suggest-api command
    schemas.py            request/response models and shared validation types
    batch.py              CSV reading for the batch (encoding, separator, title column, row validation)
    deps.py               loaded-model registry, environment configuration
  ui/
    app.py                Streamlit interface (layout only)
    client.py             HTTP client of the API (the only module that does network calls)
    results.py            pure logic: CSV merge of batch results, test-metrics table
    mode.py               pure logic: user / developer mode from the URL, model used in user mode
    sample.py             generates sample_titles.csv (test-set titles)
    sample_titles.csv     sample file offered for download in the "File" tab (versioned)
lab1/
  artifacts/              trained models (downloaded from the HF Hub by tag-suggest-download, recreated by tag-suggest-train)
  stackoverflow_posts.csv data
  eda.ipynb               exploratory data analysis
  task                    specification
metrics-history.jsonl     history of the metrics of every retraining, accepted or refused (versioned; created by the first retraining)
docs/historique-modeles.md  the same history as a readable page, in French (generated, do not edit)
tests/                    pytest tests
Dockerfile                single image: Nginx + FastAPI + Streamlit under supervisord (ADR-0010)
docker/                   nginx.conf, supervisord.conf, entrypoint.sh, download_weights.py
scripts/smoke_test.sh     smoke test of the image
docs/adr/                 decision records
```

Dependency rule: the UI only talks to the API over HTTP and never imports the models; the API depends on the models, never the other way round.

### Setup

The project is managed with [uv](https://docs.astral.sh/uv/) (Python 3.12, dependencies in `pyproject.toml`, locked in `uv.lock`). Install uv, then from the repository root:

```bash
uv sync                      # project + dev group (pytest, ruff)
uv sync --group notebook     # also jupyter, matplotlib, seaborn (for eda.ipynb)
```

uv creates `.venv/` with the right Python version. Run commands with `uv run` (for example `uv run pytest`) or activate the environment (Windows: `.venv\Scripts\activate`, Linux / macOS: `source .venv/bin/activate`).

`torch` depends on the platform, through uv sources in `pyproject.toml`:

- **Windows**: PyTorch CUDA 13.2 wheels (RTX 4060). Check with `uv run python -c "import torch; print(torch.cuda.is_available())"`.
- **Linux**: PyTorch CPU wheels, without any NVIDIA library (Docker image and CI). Use `uv sync --frozen --no-dev` for a runtime-only install. BERT then trains much more slowly.

After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.

### Usage

From the repository root (the commands are installed by `uv sync`; the default paths do not depend on the current folder):

```bash
# Train, evaluate on the test set and save to artifacts/<model>/
uv run tag-suggest-train --model classic     # about 15 s on CPU
uv run tag-suggest-train --model bert        # about 13 min on an RTX 4060

# Suggest tags for a title
uv run tag-suggest-predict --model classic "How to declare a variable in python"
uv run tag-suggest-predict --model bert "How to declare a variable in python"
```

`tag-suggest-train` writes to `lab1/artifacts/<model>/`:

- `manifest.json`: format version, model type (`classic` or `bert`), tag vocabulary, library versions, training date and Git commit (ADR-0007);
- the model: `model.joblib` (the scikit-learn pipeline only) for the classic model, or `save_pretrained` files (safetensors, tokenizer) for BERT;
- `metrics.json`: the test metrics and the selected hyperparameters;
- `test_post_ids.json`: the test-set posts, to check that both models are evaluated on the same posts.

#### Collecting posts from the Stack Exchange API

`tag-suggest-collect` adds recent posts to the retraining data (ADR-0016). Each request asks the API for the 100 first questions posted after a given moment; the moments are spread over each year since 2010 (a golden-ratio sequence, so any series of requests stays evenly spread), every year gets the same number of requests, and `--target` (about 50 000 by default, rounded to a page of 100 per year) can be changed at any time without redoing the first requests. Only the identifier, the date, the title (HTML entities decoded) and the tags are kept, in `data/stackexchange/pages.jsonl`: nothing about the authors.

```bash
export STACKEXCHANGE_KEY=...        # free key from stackapps.com: 10,000 requests per day; never written to disk or to logs
uv run tag-suggest-collect          # without a key it works too, with the API's 300 requests per day
```

The command never asks a question, so it can run unattended, and the key is read from `STACKEXCHANGE_KEY` only. It waits for the `backoff` the API asks for (also when the command is run again right after). When the quota is used up, or after a network failure or Ctrl-C, run the same command again: requests already made are not made again. All the resume state is in one folder, `data/stackexchange/` (`pages.jsonl`, one line per request made, and `state.json`), which a workflow can cache. Exit codes: `0` the collection is complete; `3` it is incomplete and the same command resumes it (quota used up, network failure or API unavailable, Ctrl-C, `--max-requests`); `1` an error that needs a human (key refused, unexpected answer, damaged cache, missing file); `2` invalid arguments. The **recent test** is drawn first, once: 2 000 posts of the last 12 months, whatever their tags (ADR-0017), written to `data/recent_test_all_tags.jsonl` when all its requests are done (an older `data/recent_test.jsonl`, drawn among the posts of the 50 lab tags only, is no longer read). That file is never modified by a new collection nor by a new preparation; delete it only to start a new reference on purpose.

**Incremental collection** (`--incremental`). By default the collection stays frozen at its starting moment (`anchor` in `state.json`): running it again brings no newer question. With `--incremental`, once the per-year requests are done (if they are, nothing is redone), the command collects the questions posted since that moment, up to now minus `--stable-days` days (7 by default: the time for the tags of a question to settle), page after page. A "collected until" marker (`collected_until` in `state.json`, equal to the starting moment at first, so a state collected before this mode stays valid) only moves forward when a page has been saved, and each page notes where it ends: after a quota stop, a network failure, Ctrl-C or `--max-requests`, the same command resumes exactly there. Its requests have their own keys in `pages.jsonl` (`i:<moment>`, next to `y2014:7` and `r:3`), the exit codes and the unattended rules are those above (`0` once the marker reaches now minus `--stable-days` days, `3` to resume), and the key is never written or logged. A page that ends in the middle of one second does not lose the next question of that second: the next page starts at the last date of the previous one, and duplicates are removed when the cache is read. `tag-suggest-prepare` reads these new posts as the other API posts, with no option.

```bash
uv run tag-suggest-collect --incremental     # the years first if they are not done, then the new questions
```

#### Training on a prepared dataset

`tag-suggest-prepare` builds the dataset for retraining (ADR-0016) from the lab CSV and the posts collected from the API (`data/stackexchange/`, `source` = `api`, with their date: the main source), plus, when it is there, the teacher's file (`data-prof/stackoverflow_questions.csv`, wide format, `;`, BOM, no identifier; not in Git; a manual, optional addition). If that file is missing at its default path the preparation goes on without it and says so; with `--teacher-csv` and a missing file it is an error. All are converted to one common format (identifier, date, title, tags, source); a post without identifier gets a stable negative one derived from its normalized title, so it can never collide with a Stack Overflow `post_id`. Duplicates (same identifier or same normalized title) are removed, and the historical test (the 386 ids of the `test_post_ids.json` of the published artifact) is set aside: no other post can be a copy of it. The recent test (`data/recent_test_all_tags.jsonl`) is a part of its own: its posts are absent from train and validation, and a copy of one of them under the same normalized title (the teacher's, for instance) is removed from the training data while the test post stays. The rest is split into train and validation with a fixed seed.

**Reserve for a future recent test.** The new posts (those the incremental collection brought after the starting moment of the frozen recent test, read from `state.json` in `--api-cache`) are not all used for training: `--reserve-fraction` of them (0.2 by default, `0` to turn it off) is kept out of train and validation, so that the recent test can be renewed by hand some day. The draw is a stable hash of the post identifier, not the split seed: a post is always reserved or never, whatever the other posts, their order or the seed, so the reserve does not change when more posts arrive. The reserve (fraction, starting moment, count and identifiers) is written in `dataset.json`, which stays at format version 3 (the key is optional; older datasets are read as having none) and does not change the fingerprint rules. Without a `state.json` nothing is reserved. The current recent test stays frozen and unchanged.

The **tag vocabulary comes from the data** (ADR-0017), not from the published model: every tag with at least `--min-tag-examples` posts in the training part (10 by default), except the question types `advice`, `best-practices` and `tooling-recommendation` (`--exclude-tags a,b`, empty to exclude nothing). On about 60 000 posts that gives about 1 800 tags instead of 50, and about 97 % of the posts keep at least one. Then every part is restricted to it: posts left without any tag are dropped, and counted for the recent test. A post of the historical test cannot be dropped: if the threshold is too high for that, the command says so and stops.

```bash
uv run tag-suggest-download --model classic   # the reference artifact: historical test ids
uv run tag-suggest-prepare                    # -> data/dataset/ (train.jsonl, validation.jsonl, test_historical.jsonl, test_recent.jsonl, dataset.json)
uv run tag-suggest-train --model classic --dataset data/dataset --output /some/folder
```

`dataset.json` holds a content `revision` (`sha256:...`): the same inputs always give the same files and the same revision. `tag-suggest-train --dataset` evaluates on the historical test and notes the revision in the optional `data_revision` field of the artifact manifest (artifacts published before it have no such field and still load). `dataset.json` is in `format_version` 3 and also records `min_tag_examples` and `excluded_tags`. Older datasets (version 1, three parts, or version 2, both with the fixed 50 tags) are still read and keep their revision, but `tag-suggest-retrain` refuses them: prepare the dataset again. `--reference`, `--teacher-csv`, `--api-cache`, `--recent-test`, `--output` and `--seed` change the defaults of `tag-suggest-prepare`; `--output` of `tag-suggest-train` avoids overwriting `lab1/artifacts/<model>/`.

#### Resuming a BERT training

BERT trains for up to 20 epochs. At the end of each epoch `tag-suggest-train --model bert` writes two checkpoints (ADR-0008) to `checkpoints/bert/` (change it with `--checkpoints-dir`):

- `last.pt`: everything needed to resume exactly where the training stopped (weights, AdamW and scheduler state, epoch, random states including the DataLoader's, validation history);
- `best.pt`: the weights of the epoch with the best validation micro-F1. The final artifact is produced from this one.

After an interruption, run the same command with `--resume`:

```bash
uv run tag-suggest-train --model bert --resume
```

The resumed training gives the same weights as an uninterrupted one (up to GPU numerical noise). A resume is refused, with a message listing the differences, if the hyperparameters, the tag vocabulary, the seed or the data changed since the checkpoint. Without `--resume`, a new training starts from scratch and overwrites the existing checkpoints. If there is no checkpoint yet, `--resume` simply starts from the beginning. The classic model has no checkpoints.

Checkpoints are not artifacts: they are ignored by Git (`.gitignore`) and by Docker (`.dockerignore`), and are never served.

The weights are published on a public model repo of the Hugging Face Hub (ADR-0003). Right after cloning, download them, then predict (no Git LFS, no token and no CSV needed):

```bash
uv run tag-suggest-download                  # classic/ and bert/ at the pinned revision -> lab1/artifacts/
uv run tag-suggest-predict --model classic "How to declare a variable in python"
```

`lab1/artifacts/` is not tracked by Git (it is in `.gitignore`, ADR-0016): the folder only exists after `tag-suggest-download` or `tag-suggest-train`, and retraining cannot push weights to Git. `tag-suggest-train` overwrites `lab1/artifacts/<model>/` when you retrain. The old weights remain in the Git LFS history of the repository (not needed any more); the LFS rules of `.gitattributes` are kept for that history and as a safeguard.

The retraining folders `data-prof/` (the teacher's file) and `data/` (prepared datasets), both at the repository root, are ignored by Git (`.gitignore`) and by Docker (`.dockerignore`) in the same way.

### Model weights on the Hub

`models.lock.json`, at the repository root, pins what the code deploys: the `repo_id` of the model repo and the `revision` (commit sha) of the weights. It also pins the retraining dataset (`dataset_repo_id`, `dataset_revision`, see "Retraining dataset on the Hub"); the weights commands, the CI, the deploy workflow and the image build read `repo_id` and `revision` only, without a token, whether the dataset fields are absent, `null` or set. Pinning the dataset changes the file, so the weights layer of the image is rebuilt once. `tag-suggest-download [--model classic|bert] [--dest DIR]` downloads both model folders (or only the chosen ones) at that revision, and fails with "aucune révision épinglée" while `revision` is empty. The Docker image downloads the same revision at build time (`docker/download_weights.py`, same logic without importing the package, to keep the weights layer independent from the code). `tag_suggest.hub.pinned_revision()` returns the pinned revision in Python.

A retraining publishes and pins by itself (see "Retraining the classic model"). To publish an artifact trained by hand, for instance BERT, and pin the revision:

```bash
uv run tag-suggest-publish --model classic --pin    # validates the artifact with load_artifact, uploads classic/, prints the revision
uv run tag-suggest-publish --model bert --pin
git diff models.lock.json                            # then commit the new revision
```

`tag-suggest-publish` refuses an artifact that `load_artifact` rejects. It uses your own Hub token (`HF_TOKEN` or `hf auth login`), never one stored in the repository. Without `--pin` it only prints the revision. Each publication creates a commit in the model repo, so publish the second model with `--pin` too: the pinned revision is the one of the last commit, which contains both folders. The `README.md` of the model repo (the model card) is written by `tag-suggest-retrain`, from `metrics-history.jsonl`, in the same commit as the classic weights.

One-time setup, by the repository owner (the code never creates the repo):

1. create a **public** model repo on huggingface.co with the name written in `models.lock.json` (or change `repo_id` there);
2. `uv run hf auth login` (a token with write access to that repo), or set `HF_TOKEN`;
3. run `tag-suggest-publish --model classic` and `--model bert` once, with `--pin` on the last one;
4. commit `models.lock.json`.

### Retraining dataset on the Hub

The prepared dataset (`data/dataset/`, see "Training on a prepared dataset") is versioned in a **private** dataset repo of the Hub (ADR-0016): it contains the teacher's file, which is not republished without their agreement. The repo is created by hand, in private, and its name is written in `dataset_repo_id` of `models.lock.json` (`ENISSAY3934/tag-suggest-data`); `dataset_revision` is the commit to use, `null` until the first publication. The code never creates the repo.

```bash
uv run tag-suggest-dataset publish --pin    # sends data/dataset/ as it is, prints the Hub revision, writes it in models.lock.json
git diff models.lock.json                    # then commit dataset_revision
uv run tag-suggest-dataset download          # fetches the pinned revision into data/dataset/ (replaces the files there)
```

`publish` refuses an invalid dataset (`prepare.read_dataset` checks the files against the fingerprint of `dataset.json`), a repo that cannot be found (it says to create it by hand, in private) and a **public** repo (checked through the Hub API before any upload). The folder is sent whole, with no list of files: a file added to the dataset (such as the recent test) follows without any code change, and the commit mirrors the folder exactly (data files removed locally are removed on the Hub; the dataset card `README.md` of the repo is kept). `publish` and `download` only handle the files at the root of the repo: the sub-folders `state/` and `teacher/` (below) are neither sent, nor deleted, nor downloaded with the dataset (deletions use the exact file names, never `*.jsonl`, because `*` crosses `/` in Hub patterns). `data/dataset/` is the only folder `publish` sends. Both commands need your Hub token (`HF_TOKEN` or `hf auth login`), even `download`, since the repo is private; without a token, or without a pinned `dataset_revision`, they stop with a message saying what to do. `--pin` only writes `dataset_revision` (`tag-suggest-publish --pin` only writes the weights fields), atomically: a failure leaves the file as it was.

**Collection state** (for a machine with nothing on it, such as a scheduled workflow). The same repo keeps what `tag-suggest-collect` and `tag-suggest-prepare` read besides the prepared dataset: `state/pages.jsonl` and `state/state.json` (the collection cache), `state/recent_test_all_tags.jsonl` (the frozen recent test) and `teacher/stackoverflow_questions.csv` (the teacher's file, optional).

```bash
uv run tag-suggest-dataset publish-state     # one commit: data/stackexchange/, the recent test and, if present, data-prof/stackoverflow_questions.csv
uv run tag-suggest-dataset download-state    # latest revision of the repo, files put back where collect and prepare read them
```

Both take `--cache-dir`, `--recent-test` and `--teacher-csv`; they have the same safeguards as `publish` (existing private repo, token, the repo is never created). `publish-state` requires a readable cache; the recent test and the teacher's file are optional, and when one is missing locally the one on the Hub is kept (nothing is ever deleted). Like `download-state` in the other direction, it stops, without sending anything, rather than replace a Hub state that holds more than the local one (more lines in `pages.jsonl`, a "collected until" marker further ahead in `state.json`, another recent test, another teacher's file); `--force` sends anyway, and a local state that is ahead of or equal to the Hub's goes without a question. Nothing is pinned in `models.lock.json`: `download-state` takes the **latest** revision, since the collection moves on, while `dataset_revision` keeps pointing at the prepared dataset. `download-state` stops, without writing anything, rather than silently overwrite a local state the Hub does not have (more lines in `pages.jsonl`, a further marker in `state.json`, another recent test, another teacher's file; a local state that is merely behind is updated); `--force` overwrites it. It also stops when the repo holds no state yet.

Two revisions, two roles. The **Hub revision** (commit sha, in `dataset_revision`) says which files to download. The **fingerprint** `sha256:...` of `dataset.json` says which data they hold: it is noted in the manifest of the artifacts trained on it (`data_revision`) and in the message of the published commit, and `download` checks the downloaded files against it.

### Retraining the classic model

`tag-suggest-retrain` is the one command of the retraining (ADR-0016). It retrains the **classic model** (TF-IDF + logistic regression) only: BERT is not served in production (ADR-0014), so the published BERT stays as it is in the pinned revision, and an interrupted BERT training is still resumed with `tag-suggest-train --model bert --resume` (see "Resuming a BERT training"). The command is run by hand, from a prepared dataset: it trains, compares, decides and, when the new model is accepted, **publishes it and opens a pull request**. Merging the pull request deploys, as for any change of `models.lock.json`.

```bash
uv run tag-suggest-retrain                       # train, compare, and publish + open the PR if accepted
uv run tag-suggest-retrain --no-publish          # a trial: train and compare only, nothing is published or written
uv run tag-suggest-retrain --force               # publish the model even if the threshold refused it (noted in the history)
uv run tag-suggest-retrain --download-dataset    # first fetch the pinned dataset from the Hub (token needed)
```

**Vocabulary** (ADR-0017): the new model knows the tags of the dataset (about 1 800), which are not necessarily those of the published one. Both models are scored on the same posts against the same expected tags (those of the new vocabulary); the published model cannot find the tags it does not know, so, when the two vocabularies differ, a second table, for information only, restricts both to the tags they share. With a large vocabulary the classic model uses sparse coefficients: for each tag only the 5 000 largest weights are kept (`C` chosen in {1, 4}, rare features dropped, 32-bit floats), so the memory stays within the limit of the free service. Training uses half of the cores, 6 processes at most (`--jobs N`), and takes a few minutes. The vocabulary, hence the memory, grows with the data: if the model goes over the memory limit, raise `--min-tag-examples` and prepare again. The macro F1 is an average over every tag of the vocabulary: do not compare it between two vocabularies. The API, the interface and the image need no change: they read the vocabulary from the manifest.

#### The whole workflow

1. **Collect** posts from the Stack Exchange API: `uv run tag-suggest-collect` (resumable, see "Collecting posts from the Stack Exchange API").
2. **Prepare** the dataset: `uv run tag-suggest-prepare` (see "Training on a prepared dataset").
3. **Publish the dataset** on the private dataset repo and pin it: `uv run tag-suggest-dataset publish --pin`, then commit `models.lock.json` (see "Retraining dataset on the Hub").
4. **Retrain**, from the `main` branch with a clean working tree: `uv run tag-suggest-retrain`. It needs your Hub token (`HF_TOKEN` or `hf auth login`, write access to the weights repo) and the GitHub CLI `gh`, signed in (`gh auth login`).
5. **Review the pull request** the command opened (old against new table, the decision, the pinned revisions) and **merge it**. The merge to `main` runs the CI and then the Deploy workflow, which downloads the new pinned revision of the weights into the image and deploys it on Render. Nothing else is automatic before, and nothing else is needed after.

**Rolling back**: revert the pull request on GitHub ("Revert" button, or `git revert -m 1 <merge commit>`). The previous revision is pinned again in `models.lock.json`, and the same CI and Deploy workflow redeploy it. The old weights stay on the Hub (every publication is a commit of the weights repo), so nothing has to be rebuilt; the revert also removes the line of that retraining from `metrics-history.jsonl` and from `docs/historique-modeles.md`, since both are part of the pull request.

The command:

1. downloads the **published classic model** (the revision pinned in `models.lock.json`, no token) into `data/retrain/published/`; with no pinned revision it stops before training anything;
2. evaluates it on the two frozen test sets of the dataset, the **historical test** and the **recent test**, with the functions of `metrics.py` (precision@3, recall@3, micro and macro F1);
3. trains the new model on the dataset (same `fit` as `tag-suggest-train`) and writes its artifact into `data/retrain/candidates/classic/` (never into `lab1/artifacts/`; this folder is laid out like an artifacts folder, so the publication sends it as it is);
4. evaluates the new model on the same two tests and prints the old against new table with the decision;
5. if the model is **accepted** (or `--force`): publishes it, then pins it, then writes the history, then opens the pull request (see "Publication and the pull request" below); if it is **refused**: publishes nothing and appends the refusal line to `metrics-history.jsonl` and regenerates `docs/historique-modeles.md`, both to be committed whenever you want (no pull request).

**Before anything starts** the command checks, and stops with a message when something is wrong, so that nothing is trained for nothing: the Hub token, `gh`, that the files it commits (`models.lock.json`, `metrics-history.jsonl` and `docs/historique-modeles.md`) have **no uncommitted change** (it commits those three files only, and refuses to mix them with yours), and that you are on the branch the pull request targets (`--base`, `main` by default). Consequence: what a refused run left uncommitted (the line in `metrics-history.jsonl` and the regenerated page) must be committed (or discarded) before the next run. `--no-publish` skips all these checks, since it writes nothing.

#### Publication and the pull request

For an accepted model, in this order, each step leaving a consistent state if the next one fails:

1. **Publish** `classic/` and the model card (`README.md` of the weights repo) to the Hub in **one commit** (`hub.publish_models`). Only `classic/` is replaced (its stale files are removed); `bert/` and the rest of the repo are untouched, so the new revision always holds both models. If the Hub fails, nothing has changed: run the command again.
2. **Pin** the revision obtained in `models.lock.json` (atomic write, only the weights fields). If that fails, the file is intact and the message gives the published revision.
3. **Complete the history** with the line of this retraining (`published_revision` is the revision obtained). If that fails, the previous `models.lock.json` is restored byte for byte.
4. **Regenerate** `docs/historique-modeles.md` from the history. If that fails, the publication, the pin and the history line stay, and the message says how to regenerate the page and finish by hand.
5. **Git and GitHub**: create a new branch named after the date (`retrain/classic-AAAAMMJJ-HHMMSS`, from the current branch), commit **those three files only** (whatever else you have modified or staged stays as it is), push the branch (never `main`) and open the pull request with `gh pr create` (title, and a body in French with the old against new table, the decision and the revisions). The command leaves you on that branch. If the push or `gh` fails, the weights are published and pinned, and the message gives the branch and the exact commands to finish by hand.

The **model card** shown on the Hub is generated from `metrics-history.jsonl` (the metrics of the model on the historical and the recent test, the date and the revision of its data, and the table of all the retrainings, refusals included). It is written in full at every publication: do not edit it on the Hub.

`--force` publishes a model the threshold refused (including one over the memory limit); the history line then has `decision: refused` and `forced: true`, and the pull request says so. `--force` on a model that is accepted anyway is not noted. `--force` and `--no-publish` exclude each other. The dataset is never published by this command (that is `tag-suggest-dataset`).

**Acceptance threshold**: the new micro-F1 must be **strictly better on the recent test** and lose **at most 0.01 on the historical test**, and the peak memory must stay under **300 MB** (`--memory-limit-mb`). The bounds are exact: a tie on the recent test is a refusal, a loss of exactly 0.01 on the historical test is accepted (floats are compared with a tolerance of 1e-9). Without a recent test (dataset of format version 1, or nothing collected yet) the threshold cannot be judged: the model is refused, and the reason says so. The decision and its reason are printed and written to the history.

**Memory**: a fresh Python process loads the new artifact with the common loader and makes the model suggest tags for 1,000 titles of the dataset, then reads its own peak resident memory (`/proc/self/status` on Linux, `GetProcessMemoryInfo` on Windows, no extra dependency). A fresh process, not the retraining one, which has already loaded pandas and the model being trained. Measure any artifact by hand with `uv run python -m tag_suggest.memory lab1/artifacts/classic < titles.json` (a JSON list of titles). A classic model with 50 tags (the lab one) peaks at about 192 MB on Windows, one with about 1 800 tags at about 248 MB. The service limit is 512 MB (ADR-0014): to confront the number with the container, build the image and run `docker run -m 512m ...` then `docker stats` (with about 1,800 tags in a 512 MB container, ADR-0017 measured 293 MiB for the whole container at rest and 371 MiB with the interface open during a batch of 1,000 titles). A measure that fails refuses the model; it never lets it through.

**History** (`metrics-history.jsonl`, at the repository root, versioned): JSON Lines, one line per model and per retraining, accepted or refused (`model` is always `classic` for now): date, Git commit, data (`revision` = fingerprint of the dataset, `hub_revision` = pinned Hub commit or `null`, `newest_post` = day of the most recent dated post, the date of the data), `baseline_revision` (the published weights compared with), the four metrics of the old and the new model on each test, peak memory, `decision` (`accepted` / `refused`), `reason`, `forced` (`true` when a refused model was published with `--force`) and `published_revision` (the Hub revision obtained, `null` when nothing was published). The file is only appended to: the past lines keep their exact bytes, with `\n` line endings on every platform. The line of an accepted model is committed by the command, in its pull request; a line of refusal stays in the local file, commit it when you want. A `--no-publish` trial writes no line.

**Readable history** ([`docs/historique-modeles.md`](docs/historique-modeles.md), in French): one section per retraining, newest first, with the decision and its reason, the vocabulary size, the micro-F1 of the old and the new model on each test, the peak memory and the published revision. It is generated from `metrics-history.jsonl`, which stays the source of truth: the command rewrites it each time it adds a line. Do not edit it by hand; `uv run python -m tag_suggest.history_report` regenerates it.

**`metrics.json`** of the new artifact keeps its current keys (they are the historical test, as before) and adds the recent test in a separate object, `recent_test` (the four metrics and `n_test`). `GET /api/models` serves the file as it is and the interface table only reads the four top-level metrics: neither changes.

Options: `--dataset`, `--work-dir` (default `data/retrain/`, ignored by Git and Docker), `--pin-file`, `--history`, `--memory-limit-mb`, `--jobs`, `--base`, `--force`, `--no-publish`. Hub or GitHub failures, a missing dataset, a dirty working tree or a dataset prepared with the old fixed vocabulary stop the command with a message (`Erreur : ...`); a refusal is not an error.

### API

FastAPI service that suggests tags for a title (title only, see ADR-0004; contract in ADR-0011). The served models (both by default, see `TAG_SUGGEST_MODELS`) are loaded at startup from `lab1/artifacts/<model>/`; startup does not fail if an artifact cannot be loaded, the failure is logged and `/api/health` answers 503. A model that is not served answers 503 "Modèle non chargé".

```bash
uv run tag-suggest-api                                  # http://127.0.0.1:8000 (env HOST, PORT)
uv run uvicorn tag_suggest.api.app:app --port 8000      # equivalent
```

Interactive documentation: `http://127.0.0.1:8000/api/docs` (OpenAPI schema in `/api/openapi.json`).

| Route | Description |
|---|---|
| `POST /api/suggestions` | JSON body: `title` (required, 1 to 150 characters, trimmed), `model` (`classic` by default, or `bert`), `k` (1 to 10, default 3), `min_score` (0 to 1, default 0). Returns `model`, `model_revision` and `tags` (`[{tag, score}]`, by decreasing score, at most `k`, those below `min_score` removed). Validation errors are FastAPI 422s. |
| `POST /api/suggestions/batch` | Batch: multipart form with a CSV `file` and the same parameters as form fields (`model`, `k`, `min_score`, validated like the single-title route). Returns `model`, `model_revision` and `rows`, one entry per data row: `row`, `title`, `tags` and `error` (`null` if the row is fine). `row` is the data row number: 1 is the first line after the header. See below. |
| `GET /api/health` | 200 when both models are loaded, 503 otherwise. |
| `GET /api/models` | For each model: revision, tag vocabulary and test metrics (from `metrics.json`). |

```bash
curl -X POST http://127.0.0.1:8000/api/suggestions -H "Content-Type: application/json"      -d '{"title": "How to use c# generics & c++ templates", "k": 3}'
```

Batch file format:

- UTF-8 with or without BOM; the separator (`,` or `;`, so Excel exports in French work) is detected on the header line only; a title containing a comma goes between double quotes.
- A `title` column is required; other columns are ignored. Values are read as plain text: a title such as `NA` or `null` stays a title.
- A title that is empty or longer than 150 characters (after trimming, as for a single title) is an error on its row (`error` is set, `tags` is empty); the other rows are processed. Blank lines count as rows with an empty title, except at the end of the file.
- 413 above 1 MB (1,000,000 bytes) or 1,000 data rows; 422 if the file is empty (a file with only the header row is valid: 200 with no rows), not UTF-8 or has no `title` column (the `detail` says which). The lab CSV (`lab1/stackoverflow_posts.csv`, about 10,000 rows) is refused on purpose.

```bash
curl -X POST http://127.0.0.1:8000/api/suggestions/batch -F "file=@titles.csv" -F "model=classic" -F "k=3" -F "min_score=0.1"
```

The `/api` prefix is part of the routes themselves (router with `prefix="/api"`, docs on `/api/docs`), not a `root_path`: a reverse proxy such as Nginx forwards `/api/...` unchanged, and the same URLs work with `uvicorn` alone.

Configuration (environment variables): `TAG_SUGGEST_MODELS` (served models, `classic`, `bert` or `classic,bert`; default both; an unknown name stops the startup, ADR-0014), `TAG_SUGGEST_ARTIFACTS_DIR` (artifacts folder, default `lab1/artifacts`), `TAG_SUGGEST_MODEL_REVISION` (revision reported in responses, default `local`), and for the batch `TAG_SUGGEST_BATCH_MAX_BYTES` (default 1000000), `TAG_SUGGEST_BATCH_MAX_ROWS` (default 1000) and `TAG_SUGGEST_CHUNK_SIZE` (number of titles passed to `suggest()` at a time, default 64; a *chunk* is this internal split, not a Batch). An invalid value is ignored (default used). No authentication, rate limiting or CORS.

Tests: `uv run pytest -m "not integration"` runs the API tests (`tests/test_api.py`, `tests/test_api_batch.py`) with fake suggesters (no weights, no torch); `uv run pytest -m integration` uses the real classic artifact.

### Interface

Streamlit app that only calls the API over HTTP (it never imports the models, see ADR-0006). Start the API first, then:

```bash
uv run tag-suggest-api                              # terminal 1: http://127.0.0.1:8000
uv run streamlit run tag_suggest/ui/app.py          # terminal 2: http://localhost:8501
```

The API address comes from the `TAG_SUGGEST_API_URL` environment variable (default `http://localhost:8000`; in the Docker image, an internal address that does not go through Nginx).

A toggle in the sidebar switches between two modes (ADR-0015), without login:

- **User mode** (default): a title field and the 3 most probable tags with their score, nothing else (no model choice, `k`, threshold, metrics, weights revision, comparison or "Fichier" tab). The classic model is used if the API serves it, otherwise the first served model.
- **Developer mode**: the full interface below. `?mode=dev` in the URL opens it directly, and toggling updates the URL, so the link can be shared (`?mode=dev` is removed again when going back to user mode). The choice is kept in `st.session_state`.

Developer mode:

- **"Un titre" tab**: title, model (classic by default, or BERT; only the models listed by `GET /api/models` are offered, and the comparison only when both are served), `k` (1 to 10, 3 by default) and minimum score; the "compare the two models" option shows both suggestions side by side; the test metrics of each model come from `GET /api/models`.
- **"Fichier" tab**: upload a CSV with a `title` column, see the results table and download them as a CSV that keeps the columns of the original file (matched by row number) plus `suggested_tags`, `suggested_scores` and `error`. A sample file with the test-set titles can be downloaded.
- API errors are shown as messages: 422 with the readable validation detail, 413 (file too large), API unreachable.

`tag_suggest/ui/sample_titles.csv` is a static, versioned file (the lab CSV is not in the Docker image). To regenerate it from `lab1/artifacts/classic/test_post_ids.json` (present after `tag-suggest-download` or `tag-suggest-train`) and the lab CSV: `uv run python -m tag_suggest.ui.sample`.

Tests: `tests/test_ui_client.py` (HTTP client with `httpx.MockTransport`, CSV merge) and `tests/test_ui_app.py` (the page runs with Streamlit's `AppTest` on a simulated API, no network).

### Docker

A single image (`Dockerfile` at the root, ADR-0010) runs the whole service on port **7860**: Nginx sends `/` to Streamlit and `/api/` to FastAPI (path forwarded unchanged), supervisord starts and restarts Nginx, uvicorn (`127.0.0.1:8000`) and Streamlit (`127.0.0.1:8501`), and everything runs as UID 1000 (`user`), as a Docker Space requires. The configuration is in `docker/` (`nginx.conf`, `supervisord.conf`, `entrypoint.sh`). Dependencies come from `uv sync --frozen --no-dev` (CPU torch), and the weights are baked into the image under `/opt/artifacts` (`TAG_SUGGEST_ARTIFACTS_DIR`), so the container does not need the Hub to start.

```bash
# Nominal build: weights of the revision pinned in models.lock.json, downloaded from the Hub
docker build -t tag-suggest .

docker run --rm -p 7860:7860 tag-suggest     # http://localhost:7860 (UI), http://localhost:7860/api/docs
```

The weights are downloaded in their own layer, which only depends on `models.lock.json`: changing the code does not download BERT again (438 MB). The build fails with "aucune révision épinglée" while `revision` is `null` in `models.lock.json` (see "Model weights on the Hub").

**Local build, for local verification only.** To test the image before the weights are published and pinned, take the artifacts from a local folder (named build context `artifacts`) instead of the Hub. The folder is not tracked by Git (ADR-0016) but read from the disk, so it must hold the real weights first (`uv run tag-suggest-download` or `uv run tag-suggest-train`). Never use this image to deploy: its weights are not tied to a pinned revision (the API reports `local`).

```bash
docker build -t tag-suggest:local --build-arg ARTIFACTS_SOURCE=local --build-context artifacts=lab1/artifacts .
docker run --rm -p 7860:7860 tag-suggest:local
```

Smoke test (`scripts/smoke_test.sh`, bash, also run by the CI): starts a container, waits up to 300 s (`TIMEOUT`) for `/api/health` to answer 200, checks that `/` serves Streamlit (also `/_stcore/health` through Nginx), `/api/docs`, and a `POST /api/suggestions`, then removes the container. On failure it exits non-zero and prints the container logs. Without argument it builds the image (nominal build); with an image tag it tests that image. `PORT` (default 7860) is the host port.

```bash
scripts/smoke_test.sh                  # builds then tests (needs a pinned revision)
scripts/smoke_test.sh tag-suggest:local
```

The Nginx limit on `/api/` (`client_max_body_size 2m`) is above the API batch limit (1 MB by default) so that the API itself answers 413. File uploads to Streamlit are capped at 2 MB by `--server.maxUploadSize=2` in `docker/supervisord.conf` (readable message in the uploader), with a 3 MB Nginx margin on `/`. If you raise `TAG_SUGGEST_BATCH_MAX_BYTES`, raise these three values too.

### CI

**Branches.** Work is pushed to `dev` by default, where **no CI runs**: neither on a push to `dev` nor on a pull request targeting `dev`. `dev` reaches `main` through a pull request with the usual CI, which runs again on each new push to `dev` while the pull request is open (GitHub runs no pull request CI while it has a merge conflict). The merge deploys once the CI of `main` is green. A direct push to `main` is only for changes that do not need to be verified first; the CI still runs there and still gates the deploy.

`.github/workflows/ci.yml` runs on every other push and pull request (a new run cancels the obsolete one on the same ref; `contents: read` only; checkout without Git LFS, ADR-0003):

- job `test`: `uv sync --frozen` (uv cache keyed on `uv.lock`, CPU torch), `uv run ruff check`, `uv run pytest -m "not integration"` (every test of `tests/`, including `test_data.py` and `test_metrics.py`), then the integration test: `tag-suggest-download --model classic` into a clean folder (`TAG_SUGGEST_ARTIFACTS_DIR`) and `uv run pytest -m integration`;
- job `image`: Docker build with Buildx and layer cache (`type=gha`, nothing is pushed), then `scripts/smoke_test.sh` on the built image. The weights layer only depends on `models.lock.json`, so BERT is downloaded again only when the pinned revision changes.

The integration test and the image need the weights on the Hub. While `revision` is `null` in `models.lock.json` (see "Model weights on the Hub"), a first job `pin` reports `aucune révision épinglée : intégration et image sautées` as a warning, and both are skipped instead of failing. They run, and must pass, as soon as a revision is pinned.

### Deployment

The public service runs on **Render**, free plan, with the classic model only (ADR-0014: both models need about 565 MB, the free plan has 512 MB; classic alone fits: with about 1,800 tags the container uses about 290 MiB at rest and 370 MiB with the interface open, ADR-0017). Render does not build anything: `.github/workflows/deploy.yml` builds the image with the same Dockerfile as the CI, pushes it to GHCR (`ghcr.io/enissay39/tag-suggest:<sha>` and `:latest`), triggers the Render deploy hook with `imgURL=<image>:<sha>`, waits for the deploy to be `live` through the Render API, then checks `/api/health` on the public URL and that the served revision is the pinned one.

It runs after a green CI on a push to `main`, or by hand (Actions > Deploy > Run workflow, on any branch but `dev`). Without a pinned revision it does nothing; without the Render settings below it pushes the image and skips the deploy with a warning. The service settings are in `render.yaml` (free plan, Frankfurt, health check `/api/health`, `PORT=7860`, `TAG_SUGGEST_MODELS=classic`). The free service sleeps after 15 minutes without traffic; the next request waits about a minute.

One-time setup, by the repository owner:

1. run the Deploy workflow once, so that the GHCR package exists, then make it public (GitHub profile > Packages > `tag-suggest` > Package settings > Change visibility);
2. on Render, create the service from `render.yaml` (New > Blueprint) or by hand (New > Web Service > Existing Image `ghcr.io/enissay39/tag-suggest:latest`, same settings);
3. store the settings in GitHub: secrets `RENDER_DEPLOY_HOOK` (service Settings > Deploy Hook) and `RENDER_API_KEY` (Account Settings > API Keys), variables `RENDER_SERVICE_ID` (`srv-...`) and `RENDER_URL` (`https://....onrender.com`, no trailing slash):

```bash
gh secret set RENDER_DEPLOY_HOOK      # the value is typed, not shown
gh secret set RENDER_API_KEY
gh variable set RENDER_SERVICE_ID --body srv-...
gh variable set RENDER_URL --body https://tag-suggest-xxxx.onrender.com
```

To serve both models online, switch the service to the Standard plan (2 GB) and set `TAG_SUGGEST_MODELS=classic,bert`.
