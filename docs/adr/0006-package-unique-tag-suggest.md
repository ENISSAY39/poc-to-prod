# Package unique `tag_suggest` et migration de `lab1/scripts`

Le code du lab 1 vit dans des scripts (`lab1/scripts/`) qu'on ne peut lancer que depuis leur dossier, et le pickle du modèle classique ne se recharge pas hors de ce dossier. Le service ajoute une API et une interface, qui doivent réutiliser les mêmes modèles. On crée un package Python unique `tag_suggest` (projet `tag-suggest`) à la racine du repo, organisé en modules : données, métriques, modèles (suggesteurs, format d'artefact, chargeur), entraînement et suggestion en ligne de commande, API, interface. Le code de `lab1/scripts/` y est migré ; `lab1/` garde la spécification, l'EDA et le CSV. Les dépendances vont dans un seul sens : l'interface parle à l'API en HTTP uniquement et n'importe jamais les modèles, et l'API dépend des modèles, jamais l'inverse.

## Considered Options

- **Garder `lab1/scripts/` et ajouter l'API à côté** : rien à migrer, mais le code d'entraînement n'est pas importable proprement, et on aurait deux endroits où vit la logique des suggesteurs.
- **Un package par composant (modèles, API, interface)** : les frontières seraient plus strictes, mais il faudrait versionner et installer plusieurs projets pour un service de cette taille, au lieu d'une seule source de vérité.

## Consequences

L'entraînement et la suggestion en ligne de commande deviennent des commandes du package, qui remplacent `python scripts/train.py` et `python scripts/predict.py`. L'interface suggesteur reste celle du lab 1 : `vocabulary` et `suggest(titles, k)`. Le CLAUDE.md, le README et la spécification du lab sont mis à jour avec la migration. Les tests de `data.py` et `metrics.py`, écrits par l'utilisateur, suivent le package.
