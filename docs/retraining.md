# Retraining

This document covers the monthly retraining from end to end: the GitHub Actions workflow that collects, prepares and retrains, the acceptance rule, the `tag-suggest-retrain` command, the one-time setup, a trial, the pull request, merge and rollback, and the history of the metrics. For an overview of the project, see the [README](../README.md). The data steps are detailed in [`data.md`](data.md), the models in [`models.md`](models.md), the deployment that follows the merge in [`ci-cd.md`](ci-cd.md). The decisions are in ADR-0016, ADR-0017 and [ADR-0018](adr/0018-reentrainement-cloud-deux-modeles-onnx.md) (in French).

The retraining runs **by itself in GitHub Actions**, once a month or by hand. It collects the new Stack Overflow questions, retrains **both models** (TF-IDF and a DistilBERT served as int8 ONNX) and proposes those that beat the published ones in **a single pull request to `main`**. A first DistilBERT has no published predecessor to beat: it is proposed if it fits in memory, and judged by hand at the merge. The workflow never merges: the merge, done by hand, deploys.

**Status**: the workflow ran by hand twice on 2026-12-22: a run with `models=classic` (publication on, the classic model refused, nothing published), then a run with `models=bert` alone (2 h 21 min). The duration of a run with both models has not been measured yet. The retraining of the classic model on 2026-12-20 was done locally with the command, before the workflow existed (pull request #39). The `bert` run proposed a first DistilBERT (int8 ONNX, 1,790 tags), accepted without predecessor (`acceptance.decide_first`), published and pinned by pull request #43 (weights `fe04c1ba`). Render serves both models ([`ci-cd.md`](ci-cd.md#render-settings)). The first scheduled run is on 2027-01-01.

## Overview

```mermaid
flowchart TD
    T["Trigger: the 1st of the month at 04:00 UTC,<br/>or the Run workflow button"]

    subgraph R["GitHub Actions runner: retrain.yml"]
        direction TB
        S1["1. download-state<br/>fetch the collection state"]
        S2["2. collect --incremental<br/>new questions since the last run"]
        S3["3. publish-state<br/>send the state back at once"]
        S4["4. download + prepare<br/>reference model, then the training dataset"]
        S5["5. dataset publish<br/>publish the dataset, keep its revision"]
        S6{"6. Is a retrain/... PR<br/>still open?"}
        S7["7. tag-suggest-retrain<br/>train, evaluate, decide"]
        S1 --> S2 --> S3 --> S4 --> S5 --> S6
        S6 -- no --> S7
        S6 -- yes --> STOP["Stop with success:<br/>data published, no training"]
    end
    T --> R

    SE[("Stack Exchange API")] -.-> S2
    HD[("HF Hub, private dataset<br/>tag-suggest-data")] -.-> S1
    S3 -.-> HD
    S5 -.-> HD

    S7 --> D{"Any model<br/>accepted?"}
    D -- "no (all refused)" --> NONE["Nothing is written, exit code 0:<br/>the table is in the run summary"]
    D -- yes --> HW[("HF Hub, public weights<br/>tag-suggest-models<br/>a single commit")]
    HW --> PR["Branch retrain/YYYYMMDD-HHMMSS<br/>and PR to main"]
    PR --> CI["CI of the PR<br/>(click Approve workflows to run)"]
    CI --> M{"Merged by hand?"}
    M -- yes --> DEP["deploy.yml: image with the weights<br/>of the pinned revision"]
    DEP --> REN["Render serves the new weights<br/>(models set by TAG_SUGGEST_MODELS)"]
    M -- "no, PR closed" --> OLD["Nothing changes in production"]
```

### 1 to 3. Data: collect without redoing anything

- **The collection state lives in the private dataset repo** `ENISSAY3934/tag-suggest-data` (folder `state/`): request cache, `state.json` (the "collected until" marker) and the frozen recent test. A machine with nothing on it, such as the runner, starts again where the previous run stopped.
- **Incremental collection**: the marker moves forward page after page (100 questions per page), up to now minus 7 days, the time for the tags to settle. It only moves once the page is saved, so a stop (quota, network) resumes cleanly at the next run.
- **Exit codes**: `0` complete; `3` incomplete (daily quota used up, API unavailable): the workflow **goes on** with what it has, with a warning; any other code fails the run. If the collection fails with code `1` while a Stack Exchange key is set (key refused or expired?), it is run once more without the key (300 requests per day), and the summary says to renew the key.
- **Safeguards**: `download-state` refuses to overwrite a local state further ahead than the Hub's, and `publish-state` refuses to replace a Hub state further ahead than the local one.

### 4 and 5. Dataset: prepare and publish

- The published classic model is downloaded (no token, outside the repository) for the ids of the historical test, then `tag-suggest-prepare` brings together the lab 1 CSV, the API questions and the teacher's file if the dataset repo has it (never in Git).
- Two test sets: the **historical test** (the lab 1 test posts) and the **recent test** (about 1,900 posts of the last 12 months, frozen).
- **20% of the new posts are set aside**, out of training, to renew the recent test some day. The draw is a stable hash of the identifier: a post set aside stays so.
- `tag-suggest-dataset publish` sends the dataset to the Hub **without pinning it**. The workflow reads the revision it prints and passes it to the retraining: the pull request pins it, together with the weights.
- The data is published **on every run**, even when the models are refused, and even during a trial.

### 6. A retraining pull request still open?

If a pull request from a `retrain/…` branch is still waiting for a merge, the workflow stops there (with success): a second model is not proposed on top of the first. Pull requests from a fork are ignored. Merge or close the open one before the next run.

### 7. Retrain, compare, decide

```text
tag-suggest-retrain --models classic bert --dataset-revision SHA --summary $GITHUB_STEP_SUMMARY --base main
  checks before any training
    Hub token with write access, base branch with clean files, Git identity, gh signed in
    local dataset = the one of the given Hub revision
  for each model (classic, then bert)
    download the published model (revision pinned in models.lock.json)
    train the new one
    evaluate the old and the new on the historical test and the recent test
    measure the memory of the new one (fresh process, 1,000 titles)
    decide
  if at least one model is accepted
    a single Hub commit: pinned revision + accepted models
    models.lock.json, metrics-history.jsonl, docs/historique-modeles.md
    branch retrain/YYYYMMDD-HHMMSS, push, PR to main
  otherwise
    nothing is written, exit code 0
```

## Acceptance rule

For **each model separately** (`acceptance.decide`):

| Criterion | Threshold |
|---|---|
| Micro-F1 on the recent test | strictly better than the published model |
| Micro-F1 on the historical test | at most 0.01 lower |
| Memory (peak of a fresh process) | under 300 MB for the classic model, under 180 MB for BERT (`acceptance.MEMORY_LIMITS_MB`) |

- The bounds are exact: a tie on the recent test is a refusal, a loss of exactly 0.01 on the historical test is accepted (floats are compared with a tolerance of 1e-9).
- Each model is judged **against its own predecessor**. One can be accepted and the other refused: the pull request then publishes the first one only and notes the refusal in the history.
- **First DistilBERT**: the BERT published today (`bert-base`, 50 tags, torch, type `bert`) is not a valid predecessor; only a `bert-onnx` artifact is (`retrain.PUBLISHED_TYPES`). A model without predecessor (`acceptance.decide_first`) has no F1 threshold: it is accepted if it fits in memory and the dataset has a recent test. The pull request shows it against the classic model, for information, and says "à juger au merge": you decide by merging or not. The pull request is merged whole: to keep only the classic model, close it and run again with `--models classic`.
- Without a recent test (nothing collected yet), a model cannot be judged: it is refused, and the reason says so.
- A refused model is **not an error**: the old against new table is in the run summary.
- The published revision is always "pinned revision + accepted models" (`hub.publish_models`): the weights of a pull request closed without merge never come back, even if they stay on the head of the weights repo.

**Vocabulary** (ADR-0017): the new models know the tags of the dataset (1,790 today), not necessarily those of the published ones. Both are scored on the same posts against the same expected tags (those of the new vocabulary); a tag the published model does not know is a tag it never suggests. When the vocabularies differ, a second table, for information only, restricts both models to the tags the published one knows. The vocabulary, hence the memory, grows with the data: if a model goes over its limit, raise `--min-tag-examples` of `tag-suggest-prepare`. Do not compare macro-F1 across two vocabularies.

**Memory**: a fresh Python process loads the new artifact with the common loader, makes the model suggest tags for 1,000 titles of the dataset, then reads its own peak resident memory (`VmHWM` of `/proc/self/status` on Linux, `GetProcessMemoryInfo` on Windows, no extra dependency). A fresh process, not the retraining one, which has already loaded pandas and the model being trained. A measure that fails refuses the model; it never lets it through. On Windows, a classic model with 50 tags (the lab one) peaks at about 192 MB, one with about 1,800 tags at about 248 MB. On Linux the classic model with 1,790 tags takes 271 to 281 MB, DistilBERT 146 to 153 MB; the limits keep both under the 512 MB of the free service. Measure any artifact by hand, without a container memory limit (which would make the number too low):

```bash
uv run python -m tag_suggest.memory lab1/artifacts/classic < titles.json   # a JSON list of titles
```

To confront the number with the whole container, build the image and run `docker run -m 512m ...` then `docker stats`. With the classic model alone (about 1,800 tags), ADR-0017 measured 293 MiB at rest and 371 MiB with the interface open during a batch of 1,000 titles.

## The `tag-suggest-retrain` command

The one command of the retraining (ADR-0016). The real retraining runs in the cloud only, through the workflow. The command can run locally with `--no-publish`, for debugging only.

```bash
uv run tag-suggest-retrain                       # what the workflow runs: train, compare, and publish + open the PR if one is accepted
uv run tag-suggest-retrain --models classic      # the classic model only (a few minutes; DistilBERT takes hours on CPU)
uv run tag-suggest-retrain --no-publish          # a trial: train and compare only, nothing is published or written
uv run tag-suggest-retrain --download-dataset    # first fetch the pinned dataset from the Hub (token needed)
```

| Option | Effect |
|---|---|
| `--models classic bert` | models to retrain (default: both). The published classic model is always downloaded: predecessor of the new one, or reference of a first BERT |
| `--dataset DIR` | prepared dataset (default `data/dataset/`); one prepared with the old fixed vocabulary (format version 1 or 2) is refused |
| `--download-dataset` | first downloads the dataset from the Hub into `--dataset`, at `--dataset-revision` or, without it, at the pinned one (token needed) |
| `--dataset-revision SHA` | Hub revision the dataset comes from (full 40-character sha): checked against the local files before training, then pinned in the PR. Without it, the dataset pin does not change. In a trial without a Hub token, it is not checked |
| `--memory-limit-mb MODEL=N` | peak memory limit of a model, repeatable (default `classic=300`, `bert=180`) |
| `--summary FILE` | appends the outcome and the tables to this Markdown file, even without publication (for `$GITHUB_STEP_SUMMARY`) |
| `--base BRANCH` | starting branch, and target of the PR: you must be on it (default `main`) |
| `--jobs N` | parallel training processes of the classic model (default: half of the cores, 6 at most) |
| `--force` | also publishes the models the threshold refused (including over the memory limit); the history notes `forced: true` and the PR says so; `--force` on a model that is accepted anyway is not noted |
| `--no-publish` | trial: nothing is published, written, committed or proposed; no token, `gh` or clean checkout needed. Excludes `--force` |
| `--work-dir DIR` | published models, new artifacts and BERT checkpoints (default `data/retrain/`, ignored by Git and Docker; never `lab1/artifacts/` nor `checkpoints/`) |
| `--pin-file FILE`, `--history FILE` | `models.lock.json` and `metrics-history.jsonl` (defaults at the repository root) |

**Before any training**, when it publishes, the command checks the following and stops with a message when something is wrong, so that nothing is trained for nothing:

- the Hub token can **write** to the weights repo (`auth_check`; `HF_TOKEN` or `hf auth login`);
- you are on the `--base` branch, and the three files it commits (`models.lock.json`, `metrics-history.jsonl`, `docs/historique-modeles.md`) have **no uncommitted change** (it commits those three files only, and refuses to mix them with yours);
- Git has an identity to commit;
- `gh` is signed in and sees the repository (`gh repo view`).

Then, for each model: the published model (pinned revision, no token) is downloaded into `data/retrain/published/`, the new one is trained with the same code as `tag-suggest-train` ([`models.md`](models.md#training)) into `data/retrain/candidates/<model>/`, both are evaluated on the historical and the recent test, the memory is measured, and the old against new table is printed with the decision.

### Publication and the pull request

When at least one model is accepted (or `--force`), in this order, each step leaving a consistent state if the next one fails (`release.py`):

1. **Publish** the accepted models and the model card (`README.md` of the weights repo) to the Hub in **one commit** (`hub.publish_models`). The folders of the accepted models are replaced whole; every other model folder is put back as it is at the pinned revision. If the Hub fails, nothing has changed: run the command again.
2. **Pin** the revision obtained in `models.lock.json`, and the dataset revision if `--dataset-revision` was given (atomic writes). If that fails, the file gets its original bytes back; the published revision has no effect, and the message gives it.
3. **Complete the history**: one line per retrained model, refused ones included (`published_revision` is the revision obtained, `null` for a refusal). If that fails, the original pins are restored.
4. **Regenerate** `docs/historique-modeles.md` from the history. If that fails, the pins and the history are up to date, and the message says how to regenerate the page and finish by hand.
5. **Git and GitHub**: create a new branch named after the date (`retrain/YYYYMMDD-HHMMSS`, from `--base`), commit **those three files only** (whatever else you have modified or staged stays as it is), push the branch (never the base branch) and open the pull request with `gh` (`pullrequest.py`). The title gives the fate of each model; the body, in French, holds the tables, the decisions, what the PR changes and how to roll back. The command leaves you on the new branch. If the commit, the push or `gh` fails, the weights are published and pinned, and the message gives the exact commands to finish by hand.

When **every model is refused**, nothing is published or written (no history line, no page, no PR): exit code 0, the tables are printed and in the summary.

**Exit codes**: `0` success (PR opened, all refused, or trial); `1` an error explained by a message (`Erreur : ...`: Hub or GitHub failure, missing dataset, dirty files, wrong branch, missing token, dataset with the old vocabulary); `2` invalid arguments. The dataset is never published by this command (that is `tag-suggest-dataset`).

## The `retrain.yml` workflow

`.github/workflows/retrain.yml`, one job on `ubuntu-latest` (CPU torch), 340 minutes at most (DistilBERT is estimated at about 2.5 hours, from 50 steps timed on a runner with dummy data), never cancelled by a newer run (`concurrency: retrain`, `cancel-in-progress: false`).

**Triggers**: only these two, never a push or a pull request.

- `schedule`: the 1st of the month at 04:00 UTC (`0 4 1 * *`), with both models and publication;
- `workflow_dispatch` (Actions > Retrain > Run workflow), with two inputs:
  - `publish` (boolean, checked by default): publish the accepted models and open the PR; unchecked, it is a trial (`--no-publish`). Even in a trial, the collection state and the dataset are published;
  - `models` (`classic bert` by default, `classic` or `bert`).

GitHub disables the `schedule` of a public repository after 60 days without activity. Turn it back on with "Enable workflow" (Actions > Retrain) or `gh workflow enable retrain.yml`.

**Steps**: checkout (no LFS) and Git identity `github-actions[bot]`, `uv sync --frozen`, `tag-suggest-dataset download-state`, `tag-suggest-collect --incremental`, `tag-suggest-dataset publish-state`, `tag-suggest-download --model classic` into `$RUNNER_TEMP/reference`, `tag-suggest-prepare --reference …`, `tag-suggest-dataset publish` (the revision is read from its line "Révision du Hub : <sha>"), the open-PR check, `tag-suggest-retrain --models … --dataset-revision <sha> --summary $GITHUB_STEP_SUMMARY --base <branch>`, then the reminder below.

**Publication from `main` only**: with `publish` checked, the retrain step fails if the run's branch is not the default branch. A trial is allowed elsewhere by the workflow itself, but the `retrain` environment only accepts `main` (below).

**Environment and secrets.** The job runs in the GitHub environment `retrain`, restricted to the `main` branch. Each secret is given only to the steps that use it, and no question title is printed in the logs.

| Secret | Where | Used for |
|---|---|---|
| `HF_TOKEN` | environment `retrain` | **fine-grained** Hugging Face token, read and write on the private dataset repo and the weights repo only |
| `STACKEXCHANGE_KEY` | environment `retrain`, optional | larger collection quota (10,000 requests per day instead of 300) |
| `GITHUB_TOKEN` | provided by Actions (`contents: write`, `pull-requests: write`) | push the `retrain/…` branch and open the PR |

No Trusted Publishers (OIDC): its token covers a single repo, while the retraining reads the dataset and writes the weights in the same process.

**"Approve workflows to run".** A pull request opened with `GITHUB_TOKEN` creates CI runs that wait for an approval. After a publishing run, the run summary gives the PR address and reminds you to click **"Approve workflows to run"** on the PR to start its CI, then to merge it by hand.

**Run summary**: the outcome of the collection, the tables of each model, the decision, and the PR address (or why there is none).

## One-time setup

`scripts/setup_retrain.sh` is a wizard for what only the owner can do. It never reads nor prints a token, and asks `[o/N]` before each write to GitHub (with `gh` signed in as an admin of the repository; otherwise it gives the steps to do by hand). Run it again at any time: the steps already done are skipped. Six stages:

1. Hugging Face: create a **fine-grained** token (`github-actions-retrain`), with read and write on the dataset repo and the weights repo, nothing else; an expiry of one year at most;
2. GitHub: create the environment `retrain`, deployment branches restricted to `main`, no required reviewers (the monthly run would wait for an approval);
3. GitHub: environment secret `HF_TOKEN`;
4. GitHub: environment secret `STACKEXCHANGE_KEY` (optional; a key from stackapps.com);
5. GitHub: check "Allow GitHub Actions to create and approve pull requests" (repository Settings > Actions, section "Workflow permissions"; the default permissions do not change, the job declares its own);
6. final check.

```bash
bash scripts/setup_retrain.sh
```

From PowerShell on Windows, with Git Bash:

```powershell
& "C:\Program Files\Git\bin\bash.exe" scripts/setup_retrain.sh
```

The environment and its secrets must exist **before the first scheduled run**, otherwise it fails or creates an environment without any rule. To renew an expired token, run the wizard again (stage 1 offers to create a new one).

## Trial

A short run on `main`, without publishing any weights (classic model only):

```bash
gh workflow run retrain.yml --ref main -f publish=false -f models=classic
```

It still publishes the collection state and the dataset to the private repo; only the weights are not published, and no PR is opened. Locally, `uv run tag-suggest-retrain --no-publish` trains and compares on the local dataset, for debugging only.

## Review, merge, rollback

1. **Review the pull request** the workflow opened: the old against new table of each model, the decisions, the pinned revisions. For a first DistilBERT, judge its table against the classic model.
2. Click "Approve workflows to run", wait for the CI, and **merge it**. The merge to `main` runs the CI and then the Deploy workflow, which builds the image with the weights of the new pinned revision and deploys it on Render ([`ci-cd.md`](ci-cd.md)). Nothing else is needed.
3. **Closing** the pull request instead leaves production as it is. Its weights stay on the head of the weights repo but are never pinned, and the next publication starts again from the pinned revision.

The merge changes the deployed weights, not the served models: those are set by `TAG_SUGGEST_MODELS` on Render, now `classic,bert` ([`ci-cd.md`](ci-cd.md#render-settings)). A merged DistilBERT is served at the next deploy; to stop serving it, set the variable back to `classic`, in the Render dashboard first, then in `render.yaml` on `main`, since at the next Blueprint sync, the value in `render.yaml` replaces the one in the dashboard ([`ci-cd.md`](ci-cd.md#render-settings)).

**Rolling back**: revert the merge on GitHub ("Revert" button, or `git revert -m 1 <merge commit>`). The previous revision is pinned again in `models.lock.json`, and the same CI and Deploy workflow redeploy it. The old weights stay on the Hub (every publication is a commit of the weights repo), so nothing has to be rebuilt. The revert also removes the lines of that retraining from `metrics-history.jsonl` and from `docs/historique-modeles.md`, since both are part of the pull request.

## History

**`metrics-history.jsonl`** (repository root, versioned): JSON Lines, one line per model and per publishing run, refused models included. Each line holds: `date`, `model` (`classic` or `bert`), `commit`, `data` (`revision` = fingerprint of the dataset, `hub_revision` = its Hub commit or `null`, `newest_post` = day of the most recent dated post), `baseline_revision` (the published weights compared with), `n_test`, `old` and `new` (the four metrics on each test; `old` is `null` for a first model), `reference` (the classic model a first model is shown against, else `null`), `vocabulary` (old and new size, `min_tag_examples`, lost tags), `restricted_to_published_tags` (the informative table), `memory_peak_mb`, `decision` (`accepted` / `refused`), `reason`, `forced` and `published_revision` (`null` when not published). The file is only appended to: past lines keep their exact bytes, with `\n` line endings on every platform. A run where everything is refused, or a trial, writes no line.

**[`docs/historique-modeles.md`](historique-modeles.md)** (in French): one section per model and per run, newest first, with the decision and its reason, the vocabulary size, the micro-F1 of the old and the new model on each test, the peak memory and the published revision. It is generated from `metrics-history.jsonl`, which stays the source of truth (`history_report.py`): never edit it by hand; `uv run python -m tag_suggest.history_report` regenerates it.

**Model card**: the `README.md` of the weights repo on the Hub is generated from the same history (`model_card.py`) and written in full at every publication, in the same commit as the weights: do not edit it on the Hub.

## Modules

```
tag_suggest/
  acceptance.py      acceptance rule, a pure decision: decide (with predecessor), decide_first (without)
  memory.py          peak memory of an artifact in a fresh process (no extra dependency)
  retrain.py         retrain the models and compare them with the published ones: scores, decision, tables, history line
  release.py         publish the accepted models (Hub, pins, history, page) then commit, push and open the PR
  history.py         append-only reading / writing of metrics-history.jsonl
  history_report.py  docs/historique-modeles.md, drawn from metrics-history.jsonl
  model_card.py      the model card of the weights repo, drawn from the history
  gitflow.py         the real git: guard (clean files, base branch, identity), new branch, commit of those files only, push
  pullrequest.py     the GitHub CLI `gh`: the only module that calls it
  cli/retrain.py     tag-suggest-retrain
.github/workflows/retrain.yml   the monthly workflow
scripts/setup_retrain.sh        the one-time setup wizard
```
