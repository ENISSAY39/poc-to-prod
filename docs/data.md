# Data

This document covers the data: the lab 1 CSV and problem setup, the collection of new posts from the Stack Exchange API, the preparation of the retraining dataset, and how the dataset and the collection state are kept in a private repo of the Hugging Face Hub. For an overview of the project, see the [README](../README.md). The models are in [`models.md`](models.md), the retraining that uses this data in [`retraining.md`](retraining.md).

## Modules

```
tag_suggest/
  data.py             CSV loading (keep_default_na=False: the tag `null` exists), grouping by post, tag vocabulary (top-K or minimum count), split
  stackexchange.py    collection of posts through the Stack Exchange API (resumable, incremental, frozen recent test)
  prepare.py          retraining dataset: sources -> common format -> train / validation / historical and recent tests (ADR-0016, ADR-0017)
  dataset_hub.py      tag-suggest-dataset: the prepared dataset and the collection state in a private dataset repo of the Hub
  paths.py            default paths, relative to the repository root
  cli/collect.py      tag-suggest-collect
  cli/prepare.py      tag-suggest-prepare
```

None of these modules imports the models (no torch, no scikit-learn).

## Lab 1 data and problem setup

- `lab1/stackoverflow_posts.csv`: about 4,600 posts in long format (one row per post and tag), grouped by `post_id`. The exploration is in `lab1/eda.ipynb`.
- The task is **multi-label**: each post has 1 to 5 tags. The tag vocabulary of the lab is the **50 most frequent tags** (`tag-suggest-train --vocabulary-size`); the retraining uses a much larger one (see [Vocabulary](#vocabulary)).
- Posts with no tag in the vocabulary are excluded, which keeps 83.5% of posts. In the kept posts, out-of-vocabulary tags are ignored.
- The data is split 80/10/10 by post (3,077 / 384 / 386), with the same seed (42) for both models.

The full specification is in [`lab1/task`](../lab1/task) (in French).

## Collecting posts from the Stack Exchange API

`tag-suggest-collect` collects posts for the retraining (ADR-0016). It is the main source of data.

```bash
export STACKEXCHANGE_KEY=...                 # free key from stackapps.com: 10,000 requests per day; never written to disk or to logs
uv run tag-suggest-collect                   # without a key it works too, with the API's 300 requests per day
uv run tag-suggest-collect --incremental     # the years first if they are not done, then the new questions
```

**Per-year requests.** Each request asks the API for the 100 first questions posted after a given moment. The moments are spread over each year since 2010 (a golden-ratio sequence, so any series of requests stays evenly spread), and every year gets the same number of requests. `--target` (50,000 by default, rounded to a page of 100 per year) can be changed at any time without redoing the first requests. Only the identifier, the date, the title (HTML entities decoded) and the tags are kept: nothing about the authors.

**Recent test.** It is drawn first, once: `--recent-size` posts (2,000 by default; `0` to draw none) of the last 12 months, whatever their tags (ADR-0017), written to `data/recent_test_all_tags.jsonl` when all its requests are done. This file is outside `data/dataset/`, so a new preparation does not touch it, and a new collection never modifies it. Delete it only to start a new reference on purpose. An older `data/recent_test.jsonl`, drawn among the posts of the 50 lab tags only, is no longer read.

**Incremental collection** (`--incremental`). Without it, the collection stays frozen at its starting moment (`anchor` in `state.json`): running it again brings no newer question. With it, once the per-year requests are done (nothing is redone if they are), the command collects the questions posted since that moment, up to now minus `--stable-days` days (7 by default: the time for the tags of a question to settle), page after page (100 questions per page).

- A "collected until" marker (`collected_until` in `state.json`, equal to `anchor` for a state collected before this mode) only moves forward when a page has been saved. Each page also notes where the next one starts, so a stop between the page and `state.json` does not redo it.
- The next page starts at the date of the last question of the previous one (included; duplicates are removed when the cache is read), at least one second further. A page that ends in the middle of a second loses no question.
- Its requests have their own keys in `pages.jsonl` (`i:<moment>`, next to `y2014:7` and `r:3`).

**Unattended runs.** The command never asks a question, reads the key from `STACKEXCHANGE_KEY` only, and waits for the `backoff` the API asks for (also when it is run again right after). All the resume state is in `data/stackexchange/`: `pages.jsonl` (one line per request made; a line cut by a crash is repaired) and `state.json` (starting moment, marker, backoff). Run the same command again after a stop: requests already made are not made again. `--max-requests N` stops after N requests.

Exit codes:

| Code | Meaning |
|---|---|
| `0` | complete (with `--incremental`: the marker has reached now minus `--stable-days` days) |
| `3` | incomplete, the same command resumes it: quota used up, network failure or API unavailable, Ctrl-C, `--max-requests` |
| `1` | an error that needs a human: key refused, unexpected answer, damaged cache, missing file |
| `2` | invalid arguments |

`--cache-dir` and `--recent-test` change the default paths. The retraining workflow handles these codes as described in [`retraining.md`](retraining.md#the-retrainyml-workflow).

## Preparing the retraining dataset

`tag-suggest-prepare` builds the dataset for retraining (ADR-0016) in `data/dataset/`:

```bash
uv run tag-suggest-download --model classic   # the reference artifact: historical test ids
uv run tag-suggest-prepare                    # -> data/dataset/
```

Options: `--lab1-csv` (lab 1 CSV, default `lab1/stackoverflow_posts.csv`) and `--output` (default `data/dataset/`) change the input and output paths; the others are described below.

**Sources**, converted to one common format (`post_id`, `date`, `title`, `tags`, `source`):

- the lab 1 CSV (`--lab1-csv`);
- the posts collected from the API (`--api-cache`, default `data/stackexchange/`, `source` = `api`, with their date);
- when it is there, the teacher's file (`--teacher-csv`, default `data-prof/stackoverflow_questions.csv`: wide format, `;`, BOM, no identifier; never in Git, a manual and optional addition). Missing at its default path, the preparation goes on without it and says so; missing after `--teacher-csv`, it is an error.

A post without identifier gets a stable negative one derived from its normalized title, so it never collides with a Stack Overflow `post_id`. Duplicates (same identifier or same normalized title) are removed.

**Test sets.**

- The **historical test** is the 386 posts of the `test_post_ids.json` of the reference artifact (`--reference`, default `lab1/artifacts/classic`). No other post can be a copy of it.
- The **recent test** comes from the frozen file (`--recent-test`, default `data/recent_test_all_tags.jsonl`). Its posts, and their copies under the same normalized title (the teacher's, for instance), are removed from train and validation; the test post stays.
- The rest is split into train and validation (`--val-fraction`, 0.1 by default) with a fixed seed (`--seed`).

**Reserve for a future recent test.** `--reserve-fraction` (0.2 by default, `0` to turn it off) of the **new** API posts is kept out of train, validation and vocabulary, so that the recent test can be renewed by hand some day. New posts are those dated strictly after the starting moment (`anchor`) of the `state.json` of `--api-cache`, hence after the frozen recent test; without a `state.json`, nothing is reserved. The draw is a stable hash of the post identifier (`prepare.is_reserved`), not the split seed: a post is always reserved or never, whatever the other posts, their order or the seed, so the reserve does not change when more posts arrive. It is applied after deduplication, and posts of the test sets are never reserved. The current recent test stays frozen and unchanged.

### Vocabulary

The **tag vocabulary comes from the data** (ADR-0017), not from the published model: every tag with at least `--min-tag-examples` posts in the training part (10 by default), except the question types `advice`, `best-practices` and `tooling-recommendation` (`--exclude-tags a,b`, empty to exclude nothing). On the current data (about 51,000 training posts) that gives 1,790 tags instead of 50, and about 97% of the posts keep at least one. Every part is then restricted to it: posts left without any tag are dropped (and counted, for the recent test). A post of the historical test cannot be dropped: if the threshold is too high for that, the command says so and stops.

### Output

`data/dataset/` holds `train.jsonl`, `validation.jsonl`, `test_historical.jsonl`, `test_recent.jsonl` and `dataset.json`.

- `dataset.json` is in `format_version` 3: content `revision` (`sha256:...`), vocabulary, `min_tag_examples`, `excluded_tags`, seed, counts. The same inputs always give the same files and the same revision, which only depends on the parts and the vocabulary.
- The reserve is recorded in the optional key `reserved` (`fraction`, `after`, `count`, `post_ids`); a dataset without it is read with no reserve.
- Older datasets (version 1, without recent test, and version 2, with the fixed 50 tags) are still read and keep their revision, but `tag-suggest-retrain` refuses them: prepare the dataset again.

To train on it by hand, see [`models.md`](models.md#training).

`data/` and `data-prof/` are ignored by Git (`.gitignore`) and by Docker (`.dockerignore`): never commit them nor copy them into the image.

## The dataset on the Hub

The prepared dataset is versioned in a **private** dataset repo of the Hub (ADR-0016), because it contains the teacher's file, which is not republished without their agreement. Its name is in `dataset_repo_id` of `models.lock.json` (`ENISSAY3934/tag-suggest-data`), and `dataset_revision` is the commit to use (`null` until the first publication). The repo is created by hand, in private: the code never creates it.

```bash
uv run tag-suggest-dataset publish [--source D] [--pin]   # sends data/dataset/ as it is, prints "Révision du Hub : <sha>"
uv run tag-suggest-dataset download [--dest D]            # fetches the pinned revision into data/dataset/ (replaces the files there)
```

- `publish` refuses an invalid dataset (the files are checked against the fingerprint of `dataset.json`), a repo that cannot be found (it says to create it by hand, in private) and a **public** repo (checked through the Hub API before any upload).
- The folder is sent whole, with no list of files, and the commit mirrors it (data files removed locally are removed on the Hub; the dataset card `README.md` is kept). Only the files at the **root** of the repo are handled: the sub-folders `state/` and `teacher/` (below) are neither sent, nor deleted, nor downloaded with the dataset. Deletions use exact file names, never `*.jsonl`, because `*` crosses `/` in Hub patterns.
- Both commands need a Hub token (`HF_TOKEN` or `hf auth login`), even `download`, since the repo is private. Without a token, or without a pinned `dataset_revision` for `download`, they stop with a message.
- `--pin` writes `dataset_revision` only, atomically (`tag-suggest-publish --pin` only writes the weights fields). Then commit `models.lock.json`. The retraining workflow publishes **without** `--pin`: the retraining pull request pins the dataset revision together with the weights.

### Collection state

The same repo keeps what a machine with nothing on it (such as the retraining runner) needs besides the prepared dataset: `state/pages.jsonl` and `state/state.json` (the collection cache), `state/recent_test_all_tags.jsonl` (the frozen recent test) and `teacher/stackoverflow_questions.csv` (the teacher's file, optional).

```bash
uv run tag-suggest-dataset publish-state    # one commit: data/stackexchange/, the recent test and, if present, the teacher's file
uv run tag-suggest-dataset download-state   # latest revision of the repo, files put back where collect and prepare read them
```

- Both take `--cache-dir`, `--recent-test`, `--teacher-csv` and `--force`, and have the same safeguards as `publish` (existing private repo, token).
- `publish-state` requires a readable cache. The recent test and the teacher's file are optional: when one is missing locally, the one on the Hub is kept.
- Nothing is pinned: `download-state` takes the **latest** revision, since the collection moves on, while `dataset_revision` keeps pointing at the prepared dataset. It stops when the repo holds no state yet.
- Neither side silently loses data. `download-state` stops, without writing anything, rather than overwrite a local state the Hub does not have (more lines in `pages.jsonl`, a "collected until" marker further ahead, another recent test, another teacher's file); a local state that is merely behind is updated. `publish-state` applies the same comparison the other way, and stops, without sending anything, rather than replace a Hub state that holds more than the local one. `--force` overrides either. A marker absent from an old `state.json` counts as `anchor`; the backoff does not count.

### Two revisions, two roles

The **Hub revision** (commit sha, in `dataset_revision`) says which files to download. The **fingerprint** `sha256:...` of `dataset.json` says which data they hold: it is noted in the manifest of the artifacts trained on it (`data_revision`) and in the message of the published commit, and `download` checks the downloaded files against it.
