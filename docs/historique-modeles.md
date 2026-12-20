# Historique des modèles

> Fichier généré d'après `metrics-history.jsonl` par `tag-suggest-retrain` : ne le modifiez pas à la main.
> Pour le régénérer : `uv run python -m tag_suggest.history_report`.

Chaque réentraînement du modèle classique, accepté ou refusé, le plus récent en premier. Un modèle
accepté (ou forcé) est publié sur le HF Hub ; il est déployé quand sa pull request est mergée.

Comment lire les tableaux :

- **F1 micro** : entre 0 et 1, plus haut est meilleur.
- **Ancien** : le modèle publié au moment du réentraînement. **Nouveau** : le modèle réentraîné.
- **Test historique** : le test set du premier entraînement, figé. **Test récent** : un tirage figé de
  posts des 12 derniers mois.
- Les lignes « tags du modèle remplacé » ne comptent que les tags que l'ancien modèle connaissait ;
  elles sont informatives et n'entrent pas dans la décision.

## 2026-12-20 17:59 : accepté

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
