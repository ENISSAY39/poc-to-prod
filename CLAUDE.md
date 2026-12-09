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
- **Code** : le package unique `tag_suggest/` à la racine (ADR-0006), pas de notebook pour la modélisation. `lab1/` ne garde que la spécification, l'EDA, le CSV et les artefacts.
  - `tag_suggest/data.py`, `metrics.py` : modules partagés ; `paths.py` : chemins par défaut, relatifs à la racine du repo.
  - `tag_suggest/models/classic.py`, `bert.py` : les deux modèles, avec la même interface `fit` / `suggest(titles, k)`.
  - `tag_suggest/cli/` : `uv run tag-suggest-train --model {classic,bert}` (entraînement, évaluation, sauvegarde dans `lab1/artifacts/<model>/`, versionné avec Git LFS : `*.safetensors`, `*.joblib`) et `uv run tag-suggest-predict --model {classic,bert} "<titre>"` (suggestion). Les commandes se lancent depuis la racine.
  - Prévus par d'autres tickets : `tag_suggest/api/` et `tag_suggest/ui/`.
  - **Dépendances** : l'interface (`ui/`) ne parle à l'API qu'en HTTP et n'importe jamais les modèles ; l'API dépend des modèles, jamais l'inverse.
- **Tests** : `pytest` dans `tests/` à la racine, sur `data.py` et `metrics.py`. **Écrits par l'utilisateur** : ne pas les écrire à sa place. Lint : `uv run ruff check`.

### Environnement

`.venv/` à la racine (Python 3.12), dépendances dans `pyproject.toml` (verrouillées dans `uv.lock`, installées avec `uv sync`). GPU : RTX 4060, 8 Go (CUDA).

## Commits

Toujours passer par les skills : `/commit` pour committer, `/push` pour committer et pousser. Ne jamais lancer `git commit` ou `git push` à la main.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on ENISSAY39/poc-to-prod (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default canonical labels: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
