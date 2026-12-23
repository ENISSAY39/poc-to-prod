# Serving

This document covers how the models are served: the FastAPI API, the Streamlit interface (user and developer modes), and the single Docker image that runs both. For an overview of the project, see the [README](../README.md). The deployment of the image to Render is in [`ci-cd.md`](ci-cd.md), the models themselves in [`models.md`](models.md).

## Modules

```
tag_suggest/
  api/
    app.py               FastAPI app (create_app, routes under /api), tag-suggest-api command
    schemas.py           request/response models and validation types (Title, K, MinScore, ModelName), shared with the batch
    batch.py             CSV reading for the batch (encoding, separator, title column, row validation), no HTTP
    deps.py              loaded-model registry, inference lock, environment configuration
  ui/
    app.py               Streamlit interface (layout only)
    mode.py              pure logic: user / developer mode from the URL, model used in user mode
    client.py            HTTP client of the API (the only module that does network calls)
    results.py           pure logic: CSV merge of batch results, test-metrics table
    sample.py            generates sample_titles.csv (test-set titles)
    sample_titles.csv    sample file offered in the "Fichier" tab (versioned)
Dockerfile               single image: Nginx + FastAPI + Streamlit under supervisord (ADR-0010)
docker/                  nginx.conf, supervisord.conf, entrypoint.sh, download_weights.py
scripts/smoke_test.sh    smoke test of the image
```

Dependency rule: the interface only talks to the API over HTTP and never imports `tag_suggest.models`, torch or scikit-learn; the API depends on the models, never the other way round. The API does not import torch at module level.

## API

FastAPI service that suggests tags for a title (title only, ADR-0004; contract in ADR-0011). The served models (`TAG_SUGGEST_MODELS`, both by default, ADR-0014) are loaded at startup from `lab1/artifacts/<model>/`, whatever their artifact type (`classic`, torch `bert` or `bert-onnx`). Startup does not fail if an artifact cannot be loaded: the failure is logged and `/api/health` answers 503. A model that is not served answers 503 "Modèle non chargé".

```bash
uv run tag-suggest-api                                  # http://127.0.0.1:8000 (env HOST, PORT)
uv run uvicorn tag_suggest.api.app:app --port 8000      # equivalent
```

Interactive documentation: `http://127.0.0.1:8000/api/docs` (OpenAPI schema in `/api/openapi.json`).

| Route | Description |
|---|---|
| `POST /api/suggestions` | JSON body: `title` (required, 1 to 150 characters, trimmed), `model` (`classic` by default, or `bert`), `k` (1 to 10, default 3), `min_score` (0 to 1, default 0). Returns `model`, `model_revision` and `tags` (`[{tag, score}]`, by decreasing score, at most `k`, those below `min_score` removed). Validation errors are FastAPI 422s. |
| `POST /api/suggestions/batch` | Batch: multipart form with a CSV `file` and the same parameters as form fields (`model`, `k`, `min_score`, validated like the single-title route). Returns `model`, `model_revision` and `rows`, one entry per data row: `row`, `title`, `tags` and `error` (`null` if the row is fine). `row` is the data row number: 1 is the first line after the header. |
| `GET /api/health` | 200 when every served model is loaded, 503 otherwise (the `detail` lists the missing ones). |
| `GET /api/models` | For each loaded model: revision, tag vocabulary and test metrics (from `metrics.json`). |

```bash
curl -X POST http://127.0.0.1:8000/api/suggestions -H "Content-Type: application/json" \
     -d '{"title": "How to use c# generics & c++ templates", "k": 3}'
```

Batch file format:

- UTF-8 with or without BOM; the separator (`,` or `;`, so Excel exports in French work) is detected on the header line only; a title containing a comma goes between double quotes.
- A `title` column is required; other columns are ignored. Values are read as plain text: a title such as `NA` or `null` stays a title.
- A title that is empty or longer than 150 characters (after trimming, as for a single title) is an error on its row (`error` is set, `tags` is empty); the other rows are processed. Blank lines count as rows with an empty title, except at the end of the file.
- 413 above 1 MB (1,000,000 bytes) or 1,000 data rows; 422 if the file is empty (a file with only the header row is valid: 200 with no rows), not UTF-8 or has no `title` column (the `detail` says which). The lab CSV (`lab1/stackoverflow_posts.csv`, about 10,000 rows) is refused on purpose.

```bash
curl -X POST http://127.0.0.1:8000/api/suggestions/batch -F "file=@titles.csv" -F "model=classic" -F "k=3" -F "min_score=0.1"
```

**One inference at a time.** The routes run in a thread pool, and two simultaneous inferences, even on two models, would add up their memory peaks. A single lock for all models (`deps.TurnLock`) serves the threads in their order of arrival, and is released between two chunks, so a single title does not wait for the end of a large batch. The DistilBERT ONNX model also processes titles 4 at a time internally ([`models.md`](models.md#bert)).

The `/api` prefix is part of the routes themselves (router with `prefix="/api"`), not a `root_path`: a reverse proxy such as Nginx forwards `/api/...` unchanged, and the same URLs work with `uvicorn` alone.

Configuration (environment variables; an invalid value is ignored and the default used, except an unknown model name or an empty list in `TAG_SUGGEST_MODELS`, which stops the startup):

| Variable | Default | Meaning |
|---|---|---|
| `TAG_SUGGEST_MODELS` | `classic,bert` | served models: `classic`, `bert` or `classic,bert` (ADR-0014) |
| `TAG_SUGGEST_ARTIFACTS_DIR` | `lab1/artifacts` | artifacts folder |
| `TAG_SUGGEST_MODEL_REVISION` | `local` | revision reported in responses |
| `TAG_SUGGEST_BATCH_MAX_BYTES` | `1000000` | maximal size of a batch file |
| `TAG_SUGGEST_BATCH_MAX_ROWS` | `1000` | maximal number of data rows of a batch |
| `TAG_SUGGEST_CHUNK_SIZE` | `64` | number of titles passed to `suggest()` at a time; a *chunk* is this internal split, not a batch |

No authentication, rate limiting or CORS.

Tests: `uv run pytest -m "not integration"` runs the API tests (`tests/test_api.py`, `tests/test_api_batch.py`) with fake suggesters (no weights, no torch); `uv run pytest -m integration` uses the real classic artifact.

## Interface

Streamlit app that only calls the API over HTTP (ADR-0006). Start the API first, then:

```bash
uv run tag-suggest-api                              # terminal 1: http://127.0.0.1:8000
uv run streamlit run tag_suggest/ui/app.py          # terminal 2: http://localhost:8501
```

The API address comes from `TAG_SUGGEST_API_URL` (default `http://localhost:8000`; in the Docker image, an internal address that does not go through Nginx).

A toggle in the sidebar switches between two modes (ADR-0015), without login:

- **User mode** (default): a title field and the 3 most probable tags with their score, nothing else (no model choice, `k`, threshold, metrics, weights revision, comparison or "Fichier" tab). The classic model is used if the API serves it, otherwise the first served model.
- **Developer mode**: the full interface below. `?mode=dev` in the URL opens it directly, and toggling updates the URL, so the link can be shared (`?mode=dev` is removed again when going back to user mode). The choice is kept in `st.session_state`.

Developer mode:

- **"Un titre" tab**: title, model (classic by default, or BERT; only the models listed by `GET /api/models` are offered, and the comparison only when both are served), `k` (1 to 10, 3 by default) and minimum score; the "compare the two models" option shows both suggestions side by side; the test metrics of each model come from `GET /api/models`.
- **"Fichier" tab**: upload a CSV with a `title` column, see the results table and download them as a CSV that keeps the columns of the original file (matched by row number) plus `suggested_tags`, `suggested_scores` and `error`. A sample file with the test-set titles can be downloaded.
- API errors are shown as messages: 422 with the readable validation detail, 413 (file too large), API unreachable.

`tag_suggest/ui/sample_titles.csv` is a static, versioned file (the lab CSV is not in the Docker image). To regenerate it from `lab1/artifacts/classic/test_post_ids.json` (present after `tag-suggest-download` or `tag-suggest-train`) and the lab CSV: `uv run python -m tag_suggest.ui.sample`.

Tests: `tests/test_ui_client.py` (HTTP client with `httpx.MockTransport`, CSV merge) and `tests/test_ui_app.py` (the page runs with Streamlit's `AppTest` on a simulated API, no network).

## Docker

A single image (`Dockerfile` at the root, ADR-0010) runs the whole service on port **7860**: Nginx sends `/` to Streamlit and `/api/` to FastAPI (path forwarded unchanged), supervisord starts and restarts Nginx, uvicorn (`127.0.0.1:8000`) and Streamlit (`127.0.0.1:8501`), and everything runs as UID 1000 (`user`). The configuration is in `docker/` (`nginx.conf`, `supervisord.conf`, `entrypoint.sh`). Dependencies come from `uv sync --frozen --no-dev` (CPU torch, plus `onnxruntime` and `tokenizers` for DistilBERT), and the weights of both models are baked into the image under `/opt/artifacts` (`TAG_SUGGEST_ARTIFACTS_DIR`), so the container does not need the Hub to start (`HF_HUB_OFFLINE=1`). For the fraction of CPU of the free Render plan, the image sets `MALLOC_ARENA_MAX=2` and `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` to 1 (fewer threads and malloc arenas: a few MiB saved, API threads from 62 to 24), and Streamlit runs with `--server.fileWatcherType=none` (frozen image, nothing to watch).

```bash
# Nominal build: weights of the revision pinned in models.lock.json, downloaded from the Hub
docker build -t tag-suggest .

docker run --rm -p 7860:7860 tag-suggest     # http://localhost:7860 (UI), http://localhost:7860/api/docs
```

The weights are downloaded in their own layer, which only depends on `models.lock.json`: changing the code or `uv.lock` does not download them again (the `bert/` folder is a DistilBERT ONNX of about 66 MB since pull request #43; the lab 1 `bert-base` weighed 438 MB). The build fails with "aucune révision épinglée" while `revision` is `null` in `models.lock.json` ([`models.md`](models.md#weights-on-the-hub)).

**Local build, for local verification only.** To test the image with local artifacts instead of those of the Hub, pass them as the named build context `artifacts`. The folder is not tracked by Git (ADR-0016) but read from the disk, so it must hold the real weights first (`uv run tag-suggest-download` or `uv run tag-suggest-train`). Never use this image to deploy: its weights are not tied to a pinned revision (the API reports `local`).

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

`data/`, `data-prof/`, `lab1/artifacts/` and `checkpoints/` are excluded by `.dockerignore`: never copy them into the image.
