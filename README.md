# poc-to-prod

Labs for the *poc-to-prod* course, one folder per lab.

- **Student**: GHARBI Yassine
- **Teacher**: DESCHAMPS Guillaume

## Lab 1: Stack Overflow tag suggestion

**Live demo**: <https://tag-suggest.onrender.com> (API docs: <https://tag-suggest.onrender.com/api/docs>). It runs on Render's free plan: after a period of inactivity, the first request can take a minute or so.

Given the **title** of a Stack Overflow question, the service suggests the **3 most likely tags**, each with a score. Two NLP models do the same job:

| | Model | Kind |
|---|---|---|
| Classic | TF-IDF (words + character n-grams) + one-vs-rest logistic regression | machine learning |
| BERT | Fine-tuned transformer with a multi-label head: `bert-base-uncased` in the lab; `distilbert-base-uncased` in the retraining, to be served as int8 ONNX once a first one is published and merged | deep learning |

The models are **set to be retrained every month, automatically** (first scheduled run pending): a GitHub Actions workflow collects new questions from the Stack Exchange API, retrains both models, and opens a pull request with those that beat the published ones. A first DistilBERT has no predecessor to beat: it is judged by hand, at the merge. Merging the pull request deploys the new weights; nothing is merged automatically.

Render serves the classic model only for now. BERT will be served too once a first DistilBERT has been published and merged (see [`docs/ci-cd.md`](docs/ci-cd.md)).

### Results

**Lab 1**: both models on the same test set (386 posts, same seed), vocabulary of the 50 most frequent tags, top-3 tags:

| Model | precision@3 | recall@3 | F1 micro | F1 macro |
|---|---|---|---|---|
| Classic | **0.342** | **0.718** | **0.457** | **0.468** |
| BERT | 0.335 | 0.703 | 0.448 | 0.389 |

With only about 3,000 very short training titles, character n-grams capture technical tokens well (`c#`, `.net`, `asp.net-mvc`), and BERT needs more data to learn 50 infrequent tags.

**First retraining** (2026-12-20): the classic model, retrained on about 51,000 posts (lab CSV, Stack Exchange API, teacher's file) with every tag that has at least 10 examples (1,790 tags), was accepted and is the one served:

| Test set | Posts | F1 micro before | F1 micro after |
|---|--:|--:|--:|
| Historical test (the lab 1 test posts) | 386 | 0.387 | **0.492** |
| Recent test (posts of the last 12 months) | 1,904 | 0.138 | **0.411** |

Both models are scored against the tags of the new vocabulary, so the 50-tag model cannot find most of them. Every retraining is listed in [`docs/historique-modeles.md`](docs/historique-modeles.md); the details are in [`docs/models.md`](docs/models.md).

### Architecture

```mermaid
flowchart LR
    U(["User"]) --> NG

    subgraph IMG["Docker image on Render (port 7860)"]
        NG["Nginx"] -->|"/"| UI["Streamlit interface"]
        NG -->|"/api/"| API["FastAPI"]
        UI -->|"HTTP"| API
        API --> M["Served models<br/>classic (TF-IDF): classic only for now<br/>bert (DistilBERT ONNX): not served yet"]
    end

    HW[("HF Hub, public weights repo<br/>tag-suggest-models")] -->|"pinned revision<br/>at image build"| M
    RW["retrain.yml<br/>(monthly GitHub Actions)"] -->|"accepted models"| HW
    SE[("Stack Exchange API")] --> RW
    RW <-->|"collection state, dataset"| HD[("HF Hub, private dataset repo<br/>tag-suggest-data")]
    RW -->|"pull request"| GH["main branch"]
    GH -->|"merge: CI, then deploy.yml"| IMG
```

`models.lock.json` pins the revision of the weights (and of the dataset) that the code deploys. The interface only talks to the API over HTTP and never imports the models; the API depends on the models, never the other way round.

### Layout

```
tag_suggest/        the single Python package (ADR-0006): data, metrics, models, retraining, api/, ui/, cli/
lab1/               specification (task), EDA (eda.ipynb), CSV; artifacts/ is ignored by Git
tests/              pytest tests, run by the CI
docs/               documentation (below), decision records (docs/adr/), generated model history
scripts/            smoke_test.sh (Docker image), setup_retrain.sh (one-time setup of the retraining)
docker/, Dockerfile single image: Nginx + FastAPI + Streamlit under supervisord
.github/workflows/  ci.yml, deploy.yml, retrain.yml
models.lock.json    pinned Hub revisions of the weights and of the dataset
metrics-history.jsonl  metrics of every published retraining (append-only)
```

The module-by-module layout is in each document of `docs/`.

### Setup

The project is managed with [uv](https://docs.astral.sh/uv/) (Python 3.12, dependencies in `pyproject.toml`, locked in `uv.lock`). Install uv, then from the repository root:

```bash
uv sync                      # project + dev group (pytest, ruff)
uv sync --group notebook     # also jupyter, matplotlib, seaborn (for eda.ipynb)
```

uv creates `.venv/` with the right Python version. Run commands with `uv run` (for example `uv run pytest`) or activate the environment (Windows: `.venv\Scripts\activate`, Linux / macOS: `source .venv/bin/activate`).

`torch` depends on the platform, through uv sources in `pyproject.toml`:

- **Windows**: PyTorch CUDA 13.2 wheels (RTX 4060). Check with `uv run python -c "import torch; print(torch.cuda.is_available())"`.
- **Linux**: PyTorch CPU wheels, without any NVIDIA library (Docker image, CI and retraining workflow). Use `uv sync --frozen --no-dev` for a runtime-only install. BERT then trains much more slowly.

After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.

### Quick start

From the repository root (the default paths do not depend on the current folder):

```bash
uv run tag-suggest-download                  # weights at the pinned revision -> lab1/artifacts/ (no token, no Git LFS)
uv run tag-suggest-predict --model classic "How to declare a variable in python"

uv run tag-suggest-api                       # terminal 1: API on http://127.0.0.1:8000 (docs on /api/docs)
uv run streamlit run tag_suggest/ui/app.py   # terminal 2: interface on http://localhost:8501

uv run tag-suggest-train --model classic     # train the lab 1 model from the CSV (about 15 s on CPU); overwrites lab1/artifacts/classic

uv run ruff check                            # lint
uv run pytest -m "not integration"           # fast tests, as in the CI
```

### Documentation

| Document | Content |
|---|---|
| [`docs/data.md`](docs/data.md) | Lab 1 data and problem setup, Stack Exchange collection (incremental, resumable), dataset preparation (historical and recent tests, reserve, vocabulary), private dataset and collection state on the Hub |
| [`docs/models.md`](docs/models.md) | The two models, training and BERT checkpoints, artifact format, weights on the Hub (`models.lock.json`, download, publish), results |
| [`docs/retraining.md`](docs/retraining.md) | The monthly retraining end to end: acceptance rule, `tag-suggest-retrain`, the `retrain.yml` workflow, one-time setup, trial, merge, rollback, history |
| [`docs/serving.md`](docs/serving.md) | API routes and configuration, Streamlit interface (user and developer modes), Docker image and smoke test |
| [`docs/ci-cd.md`](docs/ci-cd.md) | Branches `dev` / `main`, CI, deployment to Render, settings and secrets |
| [`docs/adr/`](docs/adr/) | Decision records, in French |
| [`GLOSSARY.md`](GLOSSARY.md) | Domain vocabulary, in French |
| [`docs/historique-modeles.md`](docs/historique-modeles.md) | History of the retrainings, in French (generated from `metrics-history.jsonl`, do not edit) |
| [`lab1/task`](lab1/task) | Full specification of the lab, in French |
