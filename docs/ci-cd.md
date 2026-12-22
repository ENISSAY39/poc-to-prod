# CI and deployment

This document covers the branches, the CI workflow, and the deployment of the Docker image to Render, with its settings and secrets. For an overview of the project, see the [README](../README.md). The image itself is described in [`serving.md`](serving.md); the third workflow, `retrain.yml`, in [`retraining.md`](retraining.md#the-retrainyml-workflow).

## Branches

Work is pushed to `dev` by default, where **no CI runs**: neither on a push to `dev` nor on a pull request targeting `dev`. `dev` reaches `main` through a pull request with the usual CI, which runs again on each new push to `dev` while the pull request is open (GitHub runs no pull request CI while it has a merge conflict). The merge deploys once the CI of `main` is green. A direct push to `main` is only for changes that do not need to be verified first; the CI still runs there and still gates the deploy.

The retraining pull requests come from `retrain/YYYYMMDD-HHMMSS` branches opened by the workflow; their CI starts after a click on "Approve workflows to run" ([`retraining.md`](retraining.md#the-retrainyml-workflow)).

## CI

`.github/workflows/ci.yml` (ADR-0013) runs on every push and pull request except those of `dev` (a new run cancels the obsolete one on the same ref; `contents: read` only; checkout without Git LFS, ADR-0003):

- job `pin`: reads the pinned `revision` of `models.lock.json`;
- job `test`: `uv sync --frozen` (uv cache keyed on `uv.lock`, CPU torch), `uv run ruff check`, `uv run pytest -m "not integration"` (every test of `tests/`), then the integration test: `tag-suggest-download --model classic` into a clean folder (`TAG_SUGGEST_ARTIFACTS_DIR`) and `uv run pytest -m integration`;
- job `image`: Docker build with Buildx and layer cache (`type=gha`, nothing is pushed), then `scripts/smoke_test.sh` on the built image. The weights layer only depends on `models.lock.json`, so the weights are downloaded again only when the pinned revision changes.

The integration test and the image need the weights on the Hub. While `revision` is `null` in `models.lock.json`, the job `pin` reports `aucune révision épinglée : intégration et image sautées` as a warning, and both are skipped instead of failing. They run, and must pass, as soon as a revision is pinned.

## Deployment

The public service runs on **Render**, free plan (512 MB), Frankfurt (ADR-0014). Render does not build anything: `.github/workflows/deploy.yml`

1. builds the image with the same Dockerfile as the CI and pushes it to GHCR (`ghcr.io/enissay39/tag-suggest:<sha>` and `:latest`);
2. triggers the Render deploy hook with `imgURL=<image>:<sha>`;
3. waits for the deploy to be `live` through the Render API;
4. checks `/api/health` on the public URL, and that the classic revision served by `/api/models` is the pinned one.

It runs after a green CI on a push to `main` (a merged pull request included), or by hand (Actions > Deploy > Run workflow, on any branch but `dev`). Without a pinned revision it does nothing; without the Render settings below it pushes the image and skips the deploy with a warning. A deploy in progress is never cancelled.

Every merge that changes `models.lock.json`, such as a retraining pull request, deploys the weights of the new pinned revision; its revert redeploys the previous ones ([`retraining.md`](retraining.md#review-merge-rollback)).

### Render settings

The service settings are in `render.yaml`: image `ghcr.io/enissay39/tag-suggest:latest`, free plan, Frankfurt, health check `/api/health`, `autoDeploy: false` (the Deploy workflow deploys), `PORT=7860` and `TAG_SUGGEST_MODELS=classic`. The free service sleeps after 15 minutes without traffic; the next request waits about a minute.

**Served models.** Render serves the classic model only for now: the `bert/` folder of the pinned revision is still the lab 1 `bert-base` with torch, and both models together needed about 565 MB (ADR-0014). The retrained DistilBERT, served as int8 ONNX without torch (about 150 MB), is meant to fit next to the classic model (about 280 MB) in the 512 MB of the free plan; this has not been checked on Render yet. `TAG_SUGGEST_MODELS` is to be switched to `classic,bert` **only after the merge of a published DistilBERT ONNX** (the first one comes from a retraining pull request), in the Render service settings and in `render.yaml`. Merging that pull request alone changes the deployed weights, not the served models. Serving both models also remains possible on the Standard plan (2 GB), whatever the BERT artifact.

### One-time setup

By the repository owner:

1. run the Deploy workflow once, so that the GHCR package exists, then make it public (GitHub profile > Packages > `tag-suggest` > Package settings > Change visibility);
2. on Render, create the service from `render.yaml` (New > Blueprint) or by hand (New > Web Service > Existing Image `ghcr.io/enissay39/tag-suggest:latest`, same settings);
3. store the settings in GitHub: secrets `RENDER_DEPLOY_HOOK` (service Settings > Deploy Hook) and `RENDER_API_KEY` (Account Settings > API Keys), variables `RENDER_SERVICE_ID` (`srv-...`) and `RENDER_URL` (`https://....onrender.com`, no trailing slash):

```bash
gh secret set RENDER_DEPLOY_HOOK      # the value is typed, not shown
gh secret set RENDER_API_KEY
gh variable set RENDER_SERVICE_ID --body srv-...
gh variable set RENDER_URL --body https://tag-suggest-xxxx.onrender.com
```

The retraining needs its own setup (environment `retrain`, `HF_TOKEN`, `STACKEXCHANGE_KEY`): see [`retraining.md`](retraining.md#one-time-setup).

## Secrets and variables

| Name | Kind | Where | Used by |
|---|---|---|---|
| `RENDER_DEPLOY_HOOK` | secret | repository | `deploy.yml`: triggers the deploy |
| `RENDER_API_KEY` | secret | repository | `deploy.yml`: waits for `live` |
| `RENDER_SERVICE_ID` | variable | repository | `deploy.yml` |
| `RENDER_URL` | variable | repository | `deploy.yml`: public checks |
| `HF_TOKEN` | secret | environment `retrain` (branch `main` only) | `retrain.yml`: fine-grained token, dataset repo and weights repo |
| `STACKEXCHANGE_KEY` | secret, optional | environment `retrain` | `retrain.yml`: collection quota |
| `GITHUB_TOKEN` | provided by Actions | | GHCR push (`deploy.yml`), branch and pull request (`retrain.yml`) |

The CI needs no secret: the weights repo is public.
