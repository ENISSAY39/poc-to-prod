---
status: amended by ADR-0018
---

# Tests sur trois niveaux, CI à chaque push et déploiement continu de `main`

Aucun test n'existe encore dans le repo. Un bon test passe par une interface publique et vérifie un comportement observable (réponse HTTP, erreur levée, suggestion renvoyée), jamais un détail interne. Il ne dépend ni du GPU ni du réseau, sauf les tests d'intégration marqués comme tels. On teste à trois niveaux.

- **API** : le client de test de FastAPI, avec de faux suggesteurs injectés par surcharge de dépendance (scores connus, aucun poids, aucun torch). Ce niveau couvre tout le contrat (ADR-0011) : validation, ordre et seuil des tags, champs de réponse, et tout le batch (séparateurs, BOM, titre « NA » lu comme texte, titres contenant des virgules, erreurs par ligne, 413, 422).
- **Chargeur et entraînement** : le chargeur sur de minuscules artefacts créés dans un dossier temporaire (manifeste absent ou invalide, type inconnu, version de format inconnue, version de scikit-learn différente, vocabulaire incohérent avec les labels de BERT) ; la reprise de l'entraînement BERT avec une configuration minuscule initialisée au hasard, sur CPU, qui doit donner les mêmes poids qu'un entraînement d'une traite (ADR-0008).
- **Intégration et fumée du conteneur** : un test d'intégration marqué, qui télécharge le vrai artefact classique à la révision épinglée et vérifie que « How to declare a variable in python » donne `python` en premier ; un test de fumée, qui construit l'image, la lance et attend que la santé réponde 200 et que `/` serve Streamlit. C'est le seul test qui charge réellement BERT.

Les tests de `data.py` et `metrics.py` (`tests/test_data.py`, `tests/test_metrics.py`), écrits à la demande de l'utilisateur, sont versionnés comme les autres : ils tournent dans la CI avec les tests rapides.

La CI tourne à chaque push et à chaque PR : installation uv avec cache, lint, tests rapides, test d'intégration, build de l'image avec cache des couches, puis test de fumée. Le checkout se fait sans Git LFS (ADR-0003). Le CD se déclenche sur un push vers `main` une fois la CI verte, ou à la main. Il synchronise `main` vers le Space avec l'action officielle de Hugging Face, avec un token limité en écriture au seul Space, puis vérifie la route de santé publique : le déploiement échoue si elle ne répond pas.

## Considered Options

- **Tout tester avec les vrais modèles** : fidèle, mais lent, et dépendant du GPU et du réseau. Les faux suggesteurs gardent les tests de l'API rapides, et seul le test de fumée charge BERT.
- **Tester les détails internes (fonctions de lecture du CSV, de tri)** : ces tests casseraient à chaque refactor sans prouver que le contrat tient.
- **Laisser la CI publier les poids sur le Hub** : la CI n'aurait plus besoin d'une action manuelle, mais elle aurait des droits d'écriture sur le repo modèle. La publication reste manuelle et locale. _Amendé par l'ADR-0018 : un workflow à part (`retrain.yml`, environnement `retrain` limité à `main`) publie les poids des modèles acceptés et ouvre une PR, mergée à la main ; la CI (`ci.yml`) reste sans jeton du Hub._

## Consequences

Seul le job de déploiement dépend de l'hébergeur (ADR-0009) : changer d'hébergement ne touche pas au reste de la CI. Le cache du téléchargement de BERT reste valable tant que la révision épinglée ne change pas.

## Amendement

Amendé pour la branche `dev`, où le travail est poussé par défaut : la CI n'y tourne pas, ni sur ses push ni sur les PR qui la visent. Une PR de `dev` vers `main` a la CI habituelle, comme les autres branches. Le déploiement à la main est refusé depuis `dev`.
