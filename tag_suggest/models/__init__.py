"""Modèles de suggestion : le classique et BERT, avec la même interface.

Chaque suggesteur expose `vocabulary` et `suggest(titles, k)` (voir ADR-0006). Ce
sous-package ne dépend ni de l'API ni de l'interface : c'est l'API qui dépend des modèles.
"""

from __future__ import annotations


def _classic():
    from tag_suggest.models.classic import ClassicSuggester

    return ClassicSuggester


def _bert():
    from tag_suggest.models.bert import BertSuggester

    return BertSuggester


# Nom du modèle -> fonction qui renvoie sa classe. L'import est paresseux : BERT tire torch.
SUGGESTERS = {"classic": _classic, "bert": _bert}
MODEL_NAMES = tuple(SUGGESTERS)


def suggester_class(name: str):
    """Renvoie la classe du suggesteur `name`."""
    return SUGGESTERS[name]()
