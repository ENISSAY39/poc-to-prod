# poc-to-prod

Labs for the *poc-to-prod* course, one folder per lab.

- **Student**: GHARBI Yassine
- **Teacher**: DESCHAMPS Guillaume

## Lab 1: Stack Overflow tag suggestion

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
- The task is **multi-label**: each post has 1 to 5 tags. The tag vocabulary is the **50 most frequent tags**.
- Posts with no tag in the vocabulary are excluded, which keeps 83.5% of posts. In the kept posts, out-of-vocabulary tags are ignored.
- The data is split 80/10/10 by post (3,077 / 384 / 386), with the same seed for both models.
- Hyperparameters are chosen on the validation set: `C` = 10 for the classic model, and epoch 14 of 20 for BERT.

The full specification is in [`lab1/task`](lab1/task), the model choices in [`docs/adr/`](docs/adr/) and the domain vocabulary in [`GLOSSARY.md`](GLOSSARY.md). These documents are in French.

### Layout

```
tag_suggest/              the single Python package (ADR-0006)
  data.py                 CSV loading, grouping by post, top-K tag vocabulary, split
  metrics.py              precision@k, recall@k, micro and macro F1
  paths.py                default paths (CSV, artifacts), relative to the repository root
  models/
    classic.py            classic model
    bert.py               BERT model (same interface: fit / suggest(titles, k))
  cli/
    train.py              tag-suggest-train: training, test evaluation, saving
    predict.py            tag-suggest-predict: tag suggestion for one title
lab1/
  artifacts/              trained models (stored with Git LFS, recreated by tag-suggest-train)
  stackoverflow_posts.csv data
  eda.ipynb               exploratory data analysis
  task                    specification
tests/                    pytest tests
docs/adr/                 decision records
```

Dependency rule: the future UI only talks to the future API over HTTP and never imports the models; the API depends on the models, never the other way round.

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

- the model: `model.joblib` for the classic model, or `save_pretrained` files for BERT;
- `tags.json`: the tag vocabulary;
- `metrics.json`: the test metrics and the selected hyperparameters;
- `test_post_ids.json`: the test-set posts, to check that both models are evaluated on the same posts.

The trained models are versioned with Git LFS (the BERT model is about 420 MB), so `tag-suggest-predict` works right after cloning. Install Git LFS before cloning, or run `git lfs pull` afterwards to download them. `tag-suggest-train` overwrites them when you retrain.
