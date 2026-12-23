---
status: amended by ADR-0018
---

# Vocabulaire élargi : tous les tags assez fréquents, modèle classique à coefficients creux

Le modèle publié connaît les 50 tags du lab 1. Il ne peut donc proposer ni `typescript`, ni `flutter`, ni `swiftui`, quelle que soit la quantité de données. L'enseignant demande que le modèle réentraîné connaisse le plus de tags possible. Les données préparées comptent environ 60 000 posts et 16 000 tags distincts à l'entraînement, dont la plupart n'ont que quelques exemples. Le service gratuit est limité à 512 Mo (ADR-0014), et un one-vs-rest dense coûte (nombre de tags × nombre de features) nombres : 1 000 tags et 100 000 features font 400 Mo en float32, 800 Mo en float64.

Cet ADR remplace la décision « vocabulaire de tags inchangé » de l'ADR-0016.

## Décision

- **Le vocabulaire vient des données** : tous les tags qui ont au moins `min_tag_examples` posts d'entraînement (10 par défaut, `tag-suggest-prepare --min-tag-examples`). Le découpage est fait d'abord, le vocabulaire ensuite : les tests ne décident de rien.
- **Les catégories de question sont exclues** (`advice`, `best-practices`, `tooling-recommendation`, `--exclude-tags`) : elles disent le type de la question, pas son sujet.
- **One-vs-rest creux** (`models/linear.py`) : la même régression logistique par tag (liblinear), dont on ne garde que les 5 000 poids de plus grande valeur absolue. Features vues dans 2 titres (mots) ou 5 titres (n-grammes de caractères) au moins, float32, `C` dans {1, 4}. La mémoire des coefficients est bornée par (nombre de tags × 5 000). Le réglage du lab 1 (50 tags, dense) et BERT sont inchangés.
- **Dataset en version 3** (`min_tag_examples`, `excluded_tags`). Les versions 1 et 2 restent lisibles, mais `tag-suggest-retrain` les refuse.
- **Comparaison** : le modèle publié et le nouveau sont jugés sur les mêmes posts et les mêmes bonnes réponses (les tags du vocabulaire du dataset). Un second tableau, informatif, se limite aux tags du modèle publié. Le seuil d'acceptation est inchangé.
- **Test récent** tiré parmi tous les posts récents, sans filtre de tags, dans un nouveau fichier (`data/recent_test_all_tags.jsonl`) : l'ancien, tiré parmi les posts des 50 tags, ne mesure pas un vocabulaire élargi.

## Mesures

Données de décembre 2026 (60 421 posts uniques), machine de développement (Windows, 6 processus), pipeline réel. « Vrais tags » : F1 micro des 3 suggestions contre tous les tags du test récent, hors catégories de question ; c'est le seul chiffre comparable d'un seuil à l'autre, chaque seuil ayant sa propre liste de bonnes réponses. La ligne « publié » est jugée sur les bonnes réponses du seuil 10.

| Seuil | Tags | Pic mémoire | `model.joblib` | F1 vrais tags | F1 historique | F1 récent (vocabulaire du seuil) |
|--:|--:|--:|--:|--:|--:|--:|
| publié | 50 | 192 Mo | 25 Mo | 0,116 | 0,387 | 0,138 |
| 20 | 973 | 217 Mo | 39 Mo | 0,337 | 0,492 | 0,428 |
| **10** | **1 790** | **248 Mo** | **70 Mo** | **0,346** | **0,492** | **0,411** |
| 5 | 3 380 | 309 Mo (refusé) | 131 Mo | 0,347 | 0,492 | 0,390 |

Seuils 50 et 100 : la préparation s'arrête, des posts du test historique n'ayant plus aucun tag. On retient **10** : le plus de tags sous la limite de 300 Mo parmi les seuils mesurés. Descendre à 5 ajoute 1 590 tags mais ne trouve que 18 des 462 tags attendus de cette tranche sur le test récent (seuil 10 contre 20 : 61 sur 478). Mesuré au seuil 10 dans le conteneur complet (`-m 512m`, 0,1 CPU, mémoire anonyme et noyau, sans le cache de fichiers) : 293 Mio au repos (239 avec le modèle publié), 304 pendant deux batchs de 1 000 titres en parallèle (247), 371 avec l'interface ouverte en mode développeur et un batch (313), 402 avec un CSV d'environ 1 Mo, et 481 (407) en endurance sans limite de CPU (deux vagues de 30 visiteurs avec batch). Aucun arrêt pour manque de mémoire. Un batch de 1 000 titres prend 11 à 12 s au lieu de 4 à 5 s. Rien n'a été mesuré sur Render même.

## Considered Options

- **Tous les tags** : la plupart n'ont qu'un ou deux exemples, rien à en apprendre, et le modèle ne tiendrait pas en mémoire.
- **Un top-K fixe plus grand** (500, 1 000) : la taille ne suit pas les données, et les derniers tags peuvent n'avoir presque aucun exemple.
- **Seuil plus haut** (20 et plus) : moins de tags, sans gain sur les vrais tags.
- **Seuil 5 avec moins de 5 000 poids par tag** : tiendrait peut-être en mémoire, avec plus de tags, presque jamais trouvés. Non mesuré.
- **One-vs-rest dense** : hors du budget mémoire dès quelques centaines de tags.

## Consequences

Le vocabulaire grandit avec les données, la mémoire aussi : au seuil 10, la marge sous 300 Mo est d'environ 50 Mo. Un modèle qui la dépasse est refusé ; il faut alors relever le seuil et préparer à nouveau. Le F1 macro est une moyenne sur tout le vocabulaire : il ne se compare pas entre deux vocabulaires. `model.joblib` contient un classifieur de `tag_suggest` : le code doit être déployé avant le nouvel artefact, donc la branche est mergée dans `main` avant le premier réentraînement. Le dataset doit être préparé puis republié (`tag-suggest-dataset publish --pin`). `tag-suggest-train --model bert --dataset` entraînerait BERT sur ce grand vocabulaire : ce n'est ni mesuré ni nécessaire, BERT n'étant pas servi. _Amendé par l'ADR-0018 : c'est désormais le cas, avec un DistilBERT sur tout le vocabulaire du dataset, servi en ONNX int8 et réentraîné avec le modèle classique ; la limite de 300 Mo reste celle du modèle classique seul, BERT a la sienne (180 Mo)._ La spécification du lab 1 (`lab1/task`, les K = 50 tags les plus fréquents, K paramétrable) reste respectée par `tag-suggest-train` sur le CSV du lab ; le réentraînement s'en écarte.
