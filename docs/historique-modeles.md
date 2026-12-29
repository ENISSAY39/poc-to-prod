# Historique des modèles

> Fichier généré d'après `metrics-history.jsonl` par `tag-suggest-retrain` : ne le modifiez pas à la main.
> Pour le régénérer : `uv run python -m tag_suggest.history_report`.

Deux modèles sont réentraînés : le **modèle classique** (TF-IDF et régression logistique) et
**DistilBERT** (un BERT distillé, servi en ONNX). Chacun est comparé à son prédécesseur publié et jugé
seul : une section par modèle, la plus récente en premier.

Un modèle accepté (ou forcé) est publié sur le HF Hub ; il entre dans la révision déployée quand sa pull
request est mergée. Seules les exécutions qui ont publié au moins un modèle sont ici : le refus d'un modèle
y est noté quand l'autre a été publié, mais une exécution où tout est refusé n'y laisse aucune trace.

Comment lire les tableaux :

- **F1 micro** : entre 0 et 1, plus haut est meilleur.
- **Ancien** : le modèle publié au moment du réentraînement. **Nouveau** : le modèle réentraîné.
- **Référence** : un premier modèle n'a pas d'ancien ; il est comparé au modèle classique, à titre
  informatif. Aucun seuil de F1 ne lui est appliqué : la décision se prend au merge.
- **Test historique** : le test set du premier entraînement, figé. **Test récent** : un tirage figé de
  posts des 12 derniers mois.
- Les lignes « tags du modèle remplacé » ne comptent que les tags que l'ancien modèle connaissait ;
  elles sont informatives et n'entrent pas dans la décision.

## 2026-12-29 19:47, DistilBERT : accepté

- Raison : F1 micro récent +0.0038; F1 micro historique +0.0039 (perte permise : 0.01); pic mémoire 162 Mo (limite 180 Mo)
- Vocabulaire : 1795 tags (modèle remplacé : 1790)
- Pic mémoire : 162 Mo
- Révision publiée : `fe0a97c34fd4ce5ba41b7e10b5c7d4094e557652`

| F1 micro | Posts | Ancien | Nouveau | Écart |
|---|--:|--:|--:|--:|
| Test historique | 386 | 0.4848 | 0.4888 | +0.0039 |
| Test récent | 1907 | 0.4194 | 0.4232 | +0.0038 |
| Test historique, 1713 tags du modèle remplacé | 386 | 0.4848 | 0.4897 | +0.0049 |
| Test récent, 1713 tags du modèle remplacé | 1902 | 0.4211 | 0.4238 | +0.0026 |

## 2026-12-29 19:47, modèle classique : accepté

- Raison : F1 micro récent +0.0002; F1 micro historique +0.0000 (perte permise : 0.01); pic mémoire 276 Mo (limite 300 Mo)
- Vocabulaire : 1795 tags (modèle remplacé : 1790)
- Pic mémoire : 276 Mo
- Révision publiée : `fe0a97c34fd4ce5ba41b7e10b5c7d4094e557652`

| F1 micro | Posts | Ancien | Nouveau | Écart |
|---|--:|--:|--:|--:|
| Test historique | 386 | 0.4917 | 0.4917 | +0.0000 |
| Test récent | 1907 | 0.4091 | 0.4093 | +0.0002 |
| Test historique, 1713 tags du modèle remplacé | 386 | 0.4917 | 0.4917 | +0.0000 |
| Test récent, 1713 tags du modèle remplacé | 1902 | 0.4113 | 0.4105 | -0.0008 |

## 2026-12-22 22:27, DistilBERT : premier modèle, sans prédécesseur

- Raison : pas de prédécesseur : le seuil de F1 ne s'applique pas; pic mémoire 162 Mo (limite 180 Mo)
- Premier modèle, sans prédécesseur : comparé au modèle classique (celui déjà publié)
- Vocabulaire : 1790 tags
- Pic mémoire : 162 Mo
- Révision publiée : `fe04c1bab5bd0eaffe907c10500f036fc3d4f1cd`

| F1 micro | Posts | Modèle classique (référence) | Nouveau | Écart |
|---|--:|--:|--:|--:|
| Test historique | 386 | 0.4917 | 0.4848 | -0.0068 |
| Test récent | 1904 | 0.4107 | 0.4213 | +0.0106 |

## 2026-12-20 17:59, modèle classique : accepté

- Raison : F1 micro récent +0.2730; F1 micro historique +0.1046 (perte permise : 0.01); pic mémoire 247 Mo (limite 300 Mo)
- Vocabulaire : 1790 tags (modèle remplacé : 50)
- Pic mémoire : 247 Mo
- Révision publiée : `c18023a042b8feccbf77295e35f2f917b9a4a51e`

| F1 micro | Posts | Ancien | Nouveau | Écart |
|---|--:|--:|--:|--:|
| Test historique | 386 | 0.3871 | 0.4917 | +0.1046 |
| Test récent | 1904 | 0.1377 | 0.4107 | +0.2730 |
| Test historique, 50 tags du modèle remplacé | 386 | 0.4570 | 0.4755 | +0.0185 |
| Test récent, 50 tags du modèle remplacé | 1060 | 0.3072 | 0.4385 | +0.1313 |
