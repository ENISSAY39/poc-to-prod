"""Mode d'affichage de l'interface (ADR-0015) : logique pure, sans Streamlit ni réseau.

Le mode utilisateur (défaut) ne montre que le titre et 3 tags ; le mode développeur montre toute
l'interface. Le mode est choisi par un interrupteur et partagé par le paramètre d'URL `?mode=dev`.
"""

from __future__ import annotations

from collections.abc import Sequence

USER = "user"
DEVELOPER = "developer"

URL_PARAMETER = "mode"
DEVELOPER_URL_VALUE = "dev"

# Mode utilisateur : une suggestion de 3 tags, sans seuil.
USER_MODE_K = 3
USER_MODE_MIN_SCORE = 0.0
PREFERRED_USER_MODEL = "classic"


def mode_from_url(value: str | None) -> str:
    """Mode ouvert par un paramètre d'URL : `dev` donne le mode développeur, le reste le mode utilisateur."""
    return DEVELOPER if value == DEVELOPER_URL_VALUE else USER


def url_value(mode: str) -> str | None:
    """Valeur du paramètre d'URL qui rouvre ce mode ; `None` pour le mode par défaut (pas de paramètre)."""
    return DEVELOPER_URL_VALUE if mode == DEVELOPER else None


def user_mode_model(served: Sequence[str]) -> str:
    """Modèle utilisé en mode utilisateur : le classique s'il est servi, sinon le premier modèle servi."""
    if PREFERRED_USER_MODEL in served or not served:
        return PREFERRED_USER_MODEL
    return served[0]
