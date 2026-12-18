## Projet

Repo du cours *poc-to-prod* : un lab par dossier (`lab1/`, …). Vocabulaire du domaine dans `GLOSSARY.md`, décisions dans `docs/adr/`.

### Lab 1 — Suggestion de tags Stack Overflow

Spécification complète : `lab1/task`. EDA : `lab1/eda.ipynb`.

- **But** : pour le **titre** d'une question Stack Overflow, suggérer les **3 tags** les plus probables, avec leur score.
- **Données** : `lab1/stackoverflow_posts.csv`, format long (une ligne par post et par tag), à regrouper par `post_id`. Toujours lire avec `keep_default_na=False`, car le tag `null` existe.
- **Formulation** : multi-label, vocabulaire = **top-50 tags** (paramétrable). Les posts sans tag dans le vocabulaire sont exclus. Split 80/10/10 par `post_id`, même graine pour les deux modèles.
- **Deux modèles** :
  - classique : TF-IDF + régression logistique one-vs-rest (ADR-0001) ;
  - BERT : `bert-base-uncased` fine-tuné (ADR-0002).
- **Métriques** : précision@3, rappel@3, F1 micro et F1 macro, sur le même test set.
- **Code** : le package unique `tag_suggest/` à la racine (ADR-0006), pas de notebook pour la modélisation. `lab1/` ne garde que la spécification, l'EDA, le CSV et les artefacts (`lab1/artifacts/` est ignoré par Git, voir plus bas).
  - `tag_suggest/data.py`, `metrics.py` : modules partagés ; `paths.py` : chemins par défaut, relatifs à la racine du repo.
  - `tag_suggest/models/classic.py`, `bert.py` : les deux modèles, avec la même interface `fit` / `suggest(titles, k)`.
  - `tag_suggest/models/artifact.py` : format d'artefact et chargeur commun `load_artifact(dossier)` (ADR-0007). Un dossier d'artefact contient `manifest.json` (version du format, type, vocabulaire, versions des bibliothèques, date, commit, et `data_revision`, facultatif : révision du dataset d'entraînement, absente des artefacts publiés), le modèle (`model.joblib` = pipeline scikit-learn seul, ou fichiers `save_pretrained` pour BERT), `metrics.json` et `test_post_ids.json`. Le chargeur lève `ArtifactError` si l'artefact est incohérent.
  - `tag_suggest/models/checkpoints.py` : checkpoints d'entraînement BERT (ADR-0008), distincts des artefacts. `fit(..., checkpoint_dir=, resume=)` écrit à chaque epoch `last.pt` (état complet, écriture atomique) et `best.pt` (poids seuls, quand le F1 micro de validation progresse) ; l'artefact final vient de `best.pt`. `tag-suggest-train --model bert --resume [--checkpoints-dir]` (défaut `checkpoints/bert/`, ignoré par Git et Docker) ; une reprise dont la configuration diffère lève `CheckpointError`. Hyperparamètres dans `Hyperparameters` (`pretrained` peut être un dossier local : tests sur un BERT minuscule, `tests/tiny_bert.py`). Pas de checkpoint pour le modèle classique.
  - `tag_suggest/stackexchange.py` + `cli/collect.py` : collecte par l'API Stack Exchange (ADR-0016), sans dépendance aux modèles. `uv run tag-suggest-collect` (clé dans `STACKEXCHANGE_KEY`, jamais écrite ni journalisée ; marche sans clé avec 300 requêtes par jour) demande les 100 premières questions après un instant, répartis sur chaque année depuis 2010 (suite de Weyl, même nombre de requêtes par année, `--target` ≈ 50 000), respecte `backoff` (aussi d'un run au suivant), s'arrête sans erreur quand `quota_remaining` tombe à 0 et reprend sans refaire les requêtes faites (cache `data/stackexchange/pages.jsonl`, une ligne par requête, écriture coupée réparée, `state.json` : instant de départ et backoff). Seuls identifiant, date, titre décodé et tags sont gardés. Le test récent (≈ 2 000 posts des 12 derniers mois avec un tag du vocabulaire de l'artefact de référence) est tiré une seule fois dans `data/recent_test.jsonl`, hors de `data/dataset/` pour survivre à une nouvelle préparation ; s'il existe, la commande n'y touche pas. Tests : `tests/test_stackexchange.py`, `tests/test_collect_cli.py` avec la fausse API de `tests/fake_stackexchange.py` (`httpx.MockTransport`), jamais de réseau.
  - `tag_suggest/prepare.py` + `cli/prepare.py` : dataset de réentraînement (ADR-0016), sans dépendance aux modèles (ni torch ni sklearn). `uv run tag-suggest-prepare` lit le CSV du lab 1, le fichier de l'enseignant (`data-prof/`, hors Git) et les posts de l'API (`--api-cache`), les ramène au format commun (`post_id`, `date`, `title`, `tags`, `source` ; un post sans identifiant reçoit un entier négatif dérivé du titre normalisé), dédoublonne (identifiant, titre normalisé), restreint au vocabulaire du manifeste de l'artefact de référence (`--reference`, défaut `lab1/artifacts/classic`, aussi source du test historique `test_post_ids.json`) et écrit `data/dataset/` (`train.jsonl`, `validation.jsonl`, `test_historical.jsonl`, `test_recent.jsonl`, `dataset.json` avec la révision `sha256:`). Le test récent vient du fichier figé `--recent-test` : ses posts, et les copies par titre normalisé, sont retirés de l'entraînement et de la validation (le post du test reste, même s'il vient de l'enseignant). `dataset.json` est en version 2 ; un dataset de version 1 (sans test récent) reste lisible, avec sa révision d'origine. Les tests n'utilisent ni `lab1/artifacts/` ni `data-prof/` : petits fichiers de `tmp_path` (`tests/source_files.py`).
  - `tag_suggest/dataset_hub.py` : le dataset préparé (`data/dataset/`) dans un repo dataset **privé** du HF Hub (ADR-0016), `uv run tag-suggest-dataset publish [--source D] [--pin]` / `download [--dest D]`. Le repo se crée à la main, jamais par le code (pas de `create_repo`, ni `upload_large_folder`) ; `publish` refuse un repo public ou introuvable (vérifié par `dataset_info`) et un dataset invalide, `download` et `publish` exigent un token (`HF_TOKEN`, `hf auth login`). Le dossier est publié et téléchargé en entier, sans liste de fichiers. Le nom du repo et la révision du Hub sont dans `models.lock.json` (`dataset_repo_id`, `dataset_revision`, `null` tant que rien n'est publié) ; `hub.py` lit et écrit ces champs (`read_dataset_pin`, `write_dataset_pin`) sans toucher à ceux des poids, et inversement, par écriture atomique. La CI, le déploiement et le build de l'image ne lisent que `repo_id` et `revision`. Révision du Hub (quels fichiers) et empreinte `sha256:` de `dataset.json` (quelles données, notée dans `data_revision`) sont deux choses distinctes. Tests : `tests/test_dataset_hub.py`, `tests/test_pin_consumers.py`.
  - `tag_suggest/cli/` : `uv run tag-suggest-train --model {classic,bert}` (entraînement, évaluation, sauvegarde dans `lab1/artifacts/<model>/` ou `--output`) ; `--dataset data/dataset` entraîne et valide sur le dataset préparé et évalue sur le test historique (incompatible avec `--data`, `--seed`, `--vocabulary-size`). Les poids de référence sont sur le HF Hub, à la révision épinglée dans `models.lock.json` (ADR-0003, `tag-suggest-download`) ; la CI et l'image n'utilisent pas Git LFS. `lab1/artifacts/` n'est plus suivi par Git (ignoré, ADR-0016) : les fichiers y arrivent par `tag-suggest-download` ou `tag-suggest-train`, et un réentraînement ne peut pas les committer. Les règles LFS de `.gitattributes` (`*.safetensors`, `*.joblib`) restent pour l'historique (les anciens poids y sont des pointeurs LFS) et comme garde-fou. `uv run tag-suggest-predict --model {classic,bert} "<titre>"` fait une suggestion. Les commandes se lancent depuis la racine.
  - `tag_suggest/api/` : API FastAPI (ADR-0011). `app.py` (fabrique `create_app(load_models=...)`, routes, `main` de `uv run tag-suggest-api`), `schemas.py` (types de validation `Title`, `K`, `MinScore`, `ModelName`, partagés avec le batch), `batch.py` (lecture du CSV du batch, sans HTTP), `deps.py` (registre des modèles, `get_registry`, configuration par `TAG_SUGGEST_MODELS` (modèles servis, les deux par défaut, ADR-0014), `TAG_SUGGEST_ARTIFACTS_DIR`, `TAG_SUGGEST_MODEL_REVISION`, `TAG_SUGGEST_BATCH_MAX_BYTES`, `TAG_SUGGEST_BATCH_MAX_ROWS`, `TAG_SUGGEST_CHUNK_SIZE`). Dans le code, le découpage de `suggest()` en paquets s'appelle *chunk*, jamais *batch* (glossaire). Routes montées sous `/api` dans l'application (pas de `root_path`) ; Nginx transmet le chemin intact. Ne pas importer torch au niveau module. Tests : `tests/test_api.py` et `tests/test_api_batch.py` (faux suggesteurs de `tests/fakes.py`, fixtures dans `tests/conftest.py`, injectés via `app.dependency_overrides[get_registry]`), `uv run pytest -m "not integration"` pour exclure le test sur le vrai artefact.
  - `tag_suggest/ui/` : interface Streamlit, `uv run streamlit run tag_suggest/ui/app.py`. Un interrupteur `st.toggle` de la barre latérale choisit entre le **mode utilisateur** (défaut : titre et 3 tags, ni réglages, ni métriques, ni onglet « Fichier ») et le **mode développeur** (interface complète) ; choix dans `st.session_state`, `?mode=dev` ouvre le mode développeur et l'URL suit l'interrupteur, sans login (ADR-0015). `app.py` (mise en page seule), `mode.py` (logique pure : mode d'après l'URL, modèle du mode utilisateur), `client.py` (seul module qui fait des appels HTTP ; adresse de l'API dans `TAG_SUGGEST_API_URL`, `http://localhost:8000` par défaut), `results.py` (logique pure : fusion CSV, tableau des métriques), `sample_titles.csv` (fichier d'exemple statique et versionné, régénéré par `uv run python -m tag_suggest.ui.sample`). Ne jamais importer `tag_suggest.models`, torch ni sklearn. Tests : `tests/test_ui_client.py`, `tests/test_ui_app.py`.
  - **Dépendances** : l'interface (`ui/`) ne parle à l'API qu'en HTTP et n'importe jamais les modèles ; l'API dépend des modèles, jamais l'inverse.
- **Données ignorées par Git et Docker** (ADR-0016) : `data-prof/` (fichier de l'enseignant, jamais committé) et `data/` à la racine (datasets préparés, versionnés sur le HF Hub), en plus de `lab1/artifacts/` et `checkpoints/`. Ne jamais les committer ni les copier dans l'image.
- **Tests** : `pytest` dans `tests/` à la racine, versionnés et lancés par la CI (`uv run pytest -m "not integration"`). `tests/test_data.py` et `tests/test_metrics.py` couvrent `data.py` et `metrics.py` (écrits à la demande de l'utilisateur). Lint : `uv run ruff check`.

### Environnement

`.venv/` à la racine (Python 3.12), dépendances dans `pyproject.toml` (verrouillées dans `uv.lock`, installées avec `uv sync`). GPU : RTX 4060, 8 Go (CUDA).

### Image Docker

Une seule image (`Dockerfile`, config dans `docker/` : Nginx sur 7860, FastAPI, Streamlit, supervisord, UID 1000). Build nominal : `docker build -t tag-suggest .` (poids de la révision de `models.lock.json`, qui doit être épinglée). Vérification locale uniquement : `--build-arg ARTIFACTS_SOURCE=local --build-context artifacts=lab1/artifacts` (le dossier est sur le disque, pas dans Git : `tag-suggest-download` ou `tag-suggest-train` d'abord). Test de fumée : `scripts/smoke_test.sh [image]` (bash). Détails dans la section Docker du README.

### CI

`.github/workflows/ci.yml` (ADR-0013) : lint, tests rapides, intégration (`tag-suggest-download --model classic` vers `TAG_SUGGEST_ARTIFACTS_DIR`), build de l'image et fumée, sans LFS ; intégration et image sont sautées avec un `::warning::` tant que `models.lock.json` n'épingle aucune révision. Détails dans la section CI du README.

### Déploiement

Render, offre gratuite, modèle classique seul (ADR-0014, remplace ADR-0009). `.github/workflows/deploy.yml` (après une CI verte sur `main`, ou à la main) pousse l'image sur GHCR (`ghcr.io/enissay39/tag-suggest`), déclenche le deploy hook avec `imgURL`, attend `live` puis vérifie `/api/health`. Réglages du service dans `render.yaml` ; secrets `RENDER_DEPLOY_HOOK`, `RENDER_API_KEY`, variables `RENDER_SERVICE_ID`, `RENDER_URL`. Détails dans la section Deployment du README.

## Commits

Toujours passer par les skills : `/commit` pour committer, `/push` pour committer et pousser. Ne jamais lancer `git commit` ou `git push` à la main.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on ENISSAY39/poc-to-prod (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default canonical labels: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
