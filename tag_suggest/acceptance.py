"""Seuil d'acceptation d'un nouveau modèle (ADR-0016) : une décision pure, sans fichier ni modèle.

Un nouveau modèle remplace le modèle publié seulement si, par modèle :

- son F1 micro est **strictement** meilleur sur le test récent ;
- et il perd **au plus 0,01** de F1 micro sur le test historique ;
- et, pour le modèle classique, son pic mémoire reste sous la limite (300 Mo par défaut), car le
  service gratuit est limité à 512 Mo (ADR-0014).

Sans test récent (dataset de version 1, ou collecte pas encore faite), le premier critère ne peut
pas être jugé : le modèle est refusé, avec ce motif, plutôt que publié sans comparaison.

Les F1 sont des rapports d'entiers : deux modèles aux mêmes comptes ont exactement la même valeur, et
une perte de « 0,01 pile » (0,70 puis 0,69) s'écrit 0,010000000000000009 en flottants. Les
comparaisons tolèrent donc `EPSILON`, très en dessous de la plus petite différence que 2 000 posts
peuvent produire.
"""

from __future__ import annotations

from dataclasses import dataclass

HISTORICAL_TOLERANCE = 0.01  # perte maximale de F1 micro sur le test historique
MEMORY_LIMIT_MB = 300  # pic mémoire maximal du modèle classique (1 Mo = 2**20 octets, comme `docker stats`)
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str  # une phrase, jamais vide : elle va dans le tableau et dans l'historique


def _signed(value: float) -> str:
    return f"{value:+.4f}"


def decide(
    *,
    old_historical: float,
    new_historical: float,
    old_recent: float | None,
    new_recent: float | None,
    memory_mb: float | None = None,
    memory_limit_mb: float = MEMORY_LIMIT_MB,
    memory_error: str | None = None,
) -> Decision:
    """Accepte ou refuse un nouveau modèle d'après ses F1 micro (ancien et nouveau, par test).

    `memory_mb` est le pic mémoire mesuré du modèle classique ; `None` : pas de critère mémoire
    (BERT n'est pas servi en ligne). `memory_error` : la mesure a échoué, ce qui refuse le modèle
    (on ne publie pas un modèle dont on ignore la taille).
    """
    failures: list[str] = []
    successes: list[str] = []

    if old_recent is None or new_recent is None:
        failures.append("pas de test récent : le seuil ne peut pas être jugé (voir tag-suggest-collect)")
    else:
        gain = new_recent - old_recent
        if gain > EPSILON:
            successes.append(f"F1 micro récent {_signed(gain)}")
        else:
            failures.append(f"F1 micro récent {_signed(gain)} : il doit progresser strictement")

    change = new_historical - old_historical
    if change >= -HISTORICAL_TOLERANCE - EPSILON:
        successes.append(f"F1 micro historique {_signed(change)} (perte permise : {HISTORICAL_TOLERANCE})")
    else:
        failures.append(
            f"F1 micro historique {_signed(change)} : perte au-delà du maximum ({HISTORICAL_TOLERANCE})"
        )

    if memory_error is not None:
        failures.append(f"mémoire non mesurée : {memory_error}")
    elif memory_mb is not None:
        if memory_mb > memory_limit_mb:
            failures.append(f"pic mémoire {memory_mb:.0f} Mo au-delà de la limite de {memory_limit_mb:g} Mo")
        else:
            successes.append(f"pic mémoire {memory_mb:.0f} Mo (limite {memory_limit_mb:g} Mo)")

    if failures:
        return Decision(False, "; ".join(failures))
    return Decision(True, "; ".join(successes))
