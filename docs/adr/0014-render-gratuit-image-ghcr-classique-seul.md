---
status: amended by ADR-0018
---

# Hébergement : Render gratuit, image pré-construite sur GHCR, modèle classique seul en ligne (les deux après un DistilBERT publié, ADR-0018)

Remplace l'ADR-0009 et amende l'ADR-0005 pour le seul déploiement public. L'enseignant conseille Render. Le conteneur avec les deux modèles chargés occupe environ 565 Mo au repos, alors que les offres Free et Starter de Render sont limitées à 512 Mo (Standard : 2 Go pour 25 $/mois). On choisit l'offre gratuite et on n'y sert que le modèle classique : le conteneur occupe alors environ 232 Mo au repos et 238 Mo pendant un batch de 1 000 titres (0,86 Mo), mesurés avec `-m 512m --cpus 0.1` ; la santé répond 200 en moins d'une minute.

Les modèles servis se règlent par `TAG_SUGGEST_MODELS` (`classic`, `bert`, ou les deux séparés par une virgule ; les deux par défaut). La santé répond 200 quand les modèles servis sont chargés ; un modèle non servi répond 503 « Modèle non chargé », et l'interface ne propose que les modèles de `GET /api/models`. Un nom inconnu empêche le service de démarrer, pour ne jamais charger par défaut plus que la machine ne tient.

Render ne construit pas l'image : GitHub Actions la construit, la pousse sur GHCR (`ghcr.io/enissay39/tag-suggest:<sha>` et `:latest`), puis déclenche le déploiement par le deploy hook de Render avec `imgURL`. C'est la même image, au même Dockerfile, que celle testée par la CI, et Render ne tire jamais les fichiers Git LFS du repo.

## Considered Options

- **Render Standard (25 $/mois)** : les deux modèles en ligne, conforme à l'ADR-0005, mais un coût mensuel jugé disproportionné pour un lab.
- **Render construit l'image depuis le repo** : plus simple à configurer, mais chaque build tirerait les fichiers LFS du repo (quota GitHub) et l'image en ligne ne serait pas celle de la CI.
- **Une image sans BERT ni torch pour Render** : plus petite et plus rapide à tirer, mais une deuxième image à construire et à tester ; la taille de l'image ne compte pas dans la limite de RAM.
- **Space Docker ou Gradio sur Hugging Face (ADR-0009)** : écartés, le Space Docker demande un compte PRO et l'enseignant conseille Render.

## Consequences

En ligne, la comparaison « classique vs BERT » n'est pas disponible ; elle reste disponible avec l'image lancée en local (`docker run`, les deux modèles par défaut). L'image contient toujours BERT et torch. Le service gratuit s'endort après 15 minutes sans trafic : la première requête suivante attend le réveil (environ une minute). Le paquet GHCR doit être public pour que Render le tire sans identifiants. Le workflow de déploiement a besoin de `RENDER_DEPLOY_HOOK` et `RENDER_API_KEY` (secrets) et de `RENDER_SERVICE_ID` et `RENDER_URL` (variables) ; sans eux, il pousse l'image et saute le déploiement avec un avertissement. Passer à Standard ne demande que de changer l'offre et `TAG_SUGGEST_MODELS` dans `render.yaml`.

## Amendement

Amendé par l'ADR-0018 : le BERT servi devient un DistilBERT en ONNX int8, sans torch, qui tient dans 512 Mo à côté du modèle classique (350 Mio non libérables au pire cas, les deux chargés, en émulation Docker). Le merge d'une PR qui publie ce DistilBERT ne suffit pas : il faut ensuite passer `TAG_SUGGEST_MODELS` à `classic,bert` dans `render.yaml`, et seulement à ce moment-là, car le `bert/` épinglé aujourd'hui est encore l'ancien `bert-base` torch, qui ne tient pas en mémoire. Jusque-là, ce qui précède reste vrai. Le reste ne change pas : offre gratuite, image construite par GitHub Actions et poussée sur GHCR, deploy hook.

Amendé le 23/12/2026 : c'est fait, Render sert `classic,bert` avec le DistilBERT ONNX int8 de l'ADR-0018 (PR #43, poids `fe04c1ba`). Mesuré en local (image de dev `a8aa125`, réglages passés en variables d'environnement, conteneur limité à 512 Mio) : environ 395 Mio avec une session Streamlit ouverte, et une enveloppe prudente (somme des Pss) d'environ 495 Mio. Le service suit le Blueprint `render.yaml` en Auto Sync sur `main` ; retour arrière : `TAG_SUGGEST_MODELS=classic` dans le tableau de bord, puis dans `render.yaml` sur `main`, car à la prochaine synchronisation du Blueprint, la valeur de `render.yaml` remplace celle du tableau de bord (réglages et procédure : `docs/ci-cd.md`).
