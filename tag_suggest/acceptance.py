"""Seuil d'acceptation d'un nouveau modèle (ADR-0016) : une décision pure, sans fichier ni modèle.

Un nouveau modèle remplace le modèle publié (`decide`) seulement si, par modèle :

- son F1 micro est **strictement** meilleur sur le test récent ;
- et il perd **au plus 0,01** de F1 micro sur le test historique ;
- et son pic mémoire reste sous la limite de ce modèle (`MEMORY_LIMITS_MB`), car le service gratuit est
  limité à 512 Mo (ADR-0014).

Un premier modèle, sans prédécesseur comparable (`decide_first`), n'a pas de F1 à battre : seuls comptent
sa mémoire et la présence d'un test récent, et c'est l'utilisateur qui juge ses scores au merge.

Sans test récent (dataset de version 1, ou collecte pas encore faite), un modèle ne peut pas être
jugé : il est refusé, avec ce motif, plutôt que publié sans comparaison.

Les F1 sont des rapports d'entiers : deux modèles aux mêmes comptes ont exactement la même valeur, et
une perte de « 0,01 pile » (0,70 puis 0,69) s'écrit 0,010000000000000009 en flottants. Les
comparaisons tolèrent donc `EPSILON`, très en dessous de la plus petite différence que 2 000 posts
peuvent produire.
"""

from __future__ import annotations

from dataclasses import dataclass

HISTORICAL_TOLERANCE = 0.01  # perte maximale de F1 micro sur le test historique
# Pic mémoire maximal de chaque modèle seul, en Mo de 2**20 octets (comme `docker stats`), mesuré par
# `memory.py`. Sous Linux (ticket #31), le classique en prend 271 à 281 et BERT 146 à 153. Le service complet,
# limité à 512 Mo, ralentit si les deux modèles grossissent de 100 Mo en tout, pas de 75 : pile à leur limite,
# ils auraient grossi de 56.
MEMORY_LIMITS_MB = {"classic": 300, "bert": 180}
EPSILON = 1e-9

NO_RECENT_TEST = "pas de test récent : le modèle ne peut pas être jugé (voir tag-suggest-collect)"


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str  # une phrase, jamais vide : elle va dans le tableau et dans l'historique


def _signed(value: float) -> str:
    return f"{value:+.4f}"


def _judge_memory(
    memory_mb: float | None, memory_limit_mb: float, memory_error: str | None
) -> tuple[bool, str]:
    """Le critère mémoire : tenu ou non, et pourquoi.

    Une mémoire non mesurée refuse le modèle : on ne publie pas un modèle dont on ignore la taille.
    """
    if memory_error is not None or memory_mb is None:
        return False, "mémoire non mesurée" + (f" : {memory_error}" if memory_error else "")
    if memory_mb > memory_limit_mb:
        return False, f"pic mémoire {memory_mb:.0f} Mo au-delà de la limite de {memory_limit_mb:g} Mo"
    return True, f"pic mémoire {memory_mb:.0f} Mo (limite {memory_limit_mb:g} Mo)"


def _decision(criteria: list[tuple[bool, str]]) -> Decision:
    """Accepté si tous les critères sont tenus ; un refus ne cite que ceux qui ne le sont pas."""
    failures = [reason for met, reason in criteria if not met]
    return Decision(not failures, "; ".join(failures or [reason for _, reason in criteria]))


def decide(
    *,
    old_historical: float,
    new_historical: float,
    old_recent: float | None,
    new_recent: float | None,
    memory_mb: float | None,
    memory_limit_mb: float,
    memory_error: str | None = None,
) -> Decision:
    """Accepte ou refuse un nouveau modèle d'après ses F1 micro (ancien et nouveau, par test).

    `memory_mb` est son pic mémoire ; `memory_error` dit pourquoi il n'a pas pu être mesuré.
    """
    if old_recent is None or new_recent is None:
        recent = (False, NO_RECENT_TEST)
    elif (gain := new_recent - old_recent) > EPSILON:
        recent = (True, f"F1 micro récent {_signed(gain)}")
    else:
        recent = (False, f"F1 micro récent {_signed(gain)} : il doit progresser strictement")

    change = new_historical - old_historical
    if change >= -HISTORICAL_TOLERANCE - EPSILON:
        historical = (True, f"F1 micro historique {_signed(change)} (perte permise : {HISTORICAL_TOLERANCE})")
    else:
        historical = (
            False,
            f"F1 micro historique {_signed(change)} : perte au-delà du maximum ({HISTORICAL_TOLERANCE})",
        )
    return _decision([recent, historical, _judge_memory(memory_mb, memory_limit_mb, memory_error)])


def decide_first(
    *,
    has_recent: bool,
    memory_mb: float | None,
    memory_limit_mb: float,
    memory_error: str | None = None,
) -> Decision:
    """Accepte ou refuse un premier modèle, sans prédécesseur : ses F1 n'entrent pas dans la décision."""
    scores = (
        (True, "pas de prédécesseur : le seuil de F1 ne s'applique pas")
        if has_recent
        else (False, NO_RECENT_TEST)
    )
    return _decision([scores, _judge_memory(memory_mb, memory_limit_mb, memory_error)])
