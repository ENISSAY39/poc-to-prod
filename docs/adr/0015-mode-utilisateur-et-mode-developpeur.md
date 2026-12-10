---
status: accepted
---

# Interface : un mode utilisateur par défaut et un mode développeur, choisis par un interrupteur sans login

L'interface Streamlit sert deux publics : un visiteur qui veut seulement les tags d'un titre, et le développeur qui compare les modèles et règle `k` et le seuil. L'interface propose un interrupteur « Mode développeur » dans la barre latérale, sur le principe d'un choix mode clair / sombre : aucun login, le visiteur choisit son mode. Le **mode utilisateur** est le mode par défaut : un champ titre et 3 tags avec leur score, rien d'autre. Le **mode développeur** est l'interface complète (modèle, `k`, score minimum, comparaison, métriques de test, révision des poids, onglet « Fichier »). Le choix est gardé dans `st.session_state` et reflété dans l'URL : `?mode=dev` ouvre directement le mode développeur et le lien se partage ; le mode utilisateur n'a pas de paramètre.

En mode utilisateur, le modèle est le classique s'il est servi, sinon le premier modèle servi par l'API (ADR-0014), avec `k = 3` et sans seuil. Aucun changement d'API : les deux modes appellent les mêmes routes. La résolution du mode et le choix du modèle sont de la logique pure dans `tag_suggest/ui/mode.py` ; `app.py` ne garde que la mise en page.

## Considered Options

- **Un vrai login (utilisateur / développeur)** : écarté, l'interrupteur ne protège rien et n'a pas à le faire ; le mode développeur n'expose que des réglages et des métriques déjà publics via `/api/docs`.
- **Mode développeur par défaut** : écarté, le service en ligne vise d'abord un public lambda.
- **Garder l'onglet « Fichier » en mode utilisateur, simplifié** : écarté, un fichier de titres est un usage de développeur (réglages, colonnes conservées, erreurs par ligne).
- **Interrupteur en haut de page** : écarté au profit de la barre latérale, qui ne gêne pas la mise en page de l'un ni de l'autre mode.

## Consequences

Le mode n'est pas une sécurité : n'importe qui peut passer en mode développeur, par l'interrupteur ou par `?mode=dev`. Les tests de l'interface qui supposent les réglages visibles par défaut doivent activer le mode développeur avant d'agir (par exemple `?mode=dev` ou le toggle de `AppTest`).
