---
status: amended by ADR-0014 and ADR-0018
---

# Modèles servis : le classique et BERT, le classique par défaut

Le lab 1 a produit deux suggesteurs mesurés sur le même test set (ADR-0001, ADR-0002). Le service les sert tous les deux, avec un paramètre `model` qui vaut `classic` par défaut ou `bert`. Les deux sont chargés au démarrage. Le modèle classique est le défaut parce que c'est celui dont la suggestion est la meilleure sur les métriques mesurées. Servir les deux permet au visiteur de les comparer pour un même titre.

## Considered Options

- **Servir seulement le meilleur modèle** : un seul chargement et moins de mémoire, mais la démo perd la comparaison « classique vs BERT » qui est l'objet du lab.
- **Servir seulement BERT** : c'est le modèle le plus lourd et le plus lent sur CPU, sans gain mesuré sur le test set.
- **Charger un modèle à la demande** : démarrage plus léger, mais la première requête de chaque modèle serait lente, et la route de santé ne dirait plus si le service est réellement prêt.

## Consequences

La route de santé ne répond 200 que lorsque les deux modèles sont chargés. Les deux modèles occupent la mémoire du conteneur en permanence. Chaque réponse indique le modèle et la révision des poids qui ont répondu. Si BERT dépasse un jour le modèle classique sur les métriques, changer le défaut est un changement de contrat de l'API (ADR-0011).

Amendée par l'ADR-0014 : les modèles servis se règlent par `TAG_SUGGEST_MODELS` (les deux par défaut) et la santé ne demande que ceux-là. Le déploiement public sur Render gratuit ne sert que le modèle classique. _Amendé par l'ADR-0018 : un DistilBERT en ONNX int8 tient dans 512 Mo à côté du modèle classique ; les deux modèles y seront de nouveau servis quand une PR qui le publie aura été mergée et que `TAG_SUGGEST_MODELS` sera passé à `classic,bert` dans `render.yaml` ; c'est fait le 23/12/2026 (PR #43, ADR-0014)._
