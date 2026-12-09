"""Modèles de suggestion : le classique et BERT, avec la même interface.

Chaque suggesteur expose `vocabulary` et `suggest(titles, k)` (voir ADR-0006). Ce
sous-package ne dépend ni de l'API ni de l'interface : c'est l'API qui dépend des modèles.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from tag_suggest.models.artifact import ArtifactError, load_artifact

__all__ = ["MODEL_NAMES", "ArtifactError", "Suggester", "load_artifact", "suggester_class"]


class Suggester(Protocol):
    """Ce que le chargeur rend, et que l'API et l'interface consomment (ADR-0006, ADR-0007)."""

    vocabulary: list[str]

    def suggest(self, titles: Sequence[str], k: int = 3) -> list[list[tuple[str, float]]]:
        """Pour chaque titre, les k tags les plus probables avec leur score, par score décroissant."""
        ...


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
