"""Seuil d'acceptation (ADR-0016) : la décision seule, sans entraînement ni fichier.

Le F1 micro doit être strictement meilleur sur le test récent et ne pas perdre plus de 0,01 sur le
test historique ; chaque modèle doit aussi tenir sous sa limite de mémoire. Les bornes sont testées
exactement : égalité, perte de 0,01 pile, au-delà. Un premier modèle, sans prédécesseur, n'a pas de F1 à
battre : il ne peut être refusé que sans test récent ou pour sa mémoire.
"""

from __future__ import annotations

import pytest

from tag_suggest.acceptance import MEMORY_LIMITS_MB, decide, decide_first


def decision(**overrides):
    """Un nouveau modèle sans défaut, sauf ce que le test change."""
    scores = {"old_historical": 0.60, "new_historical": 0.60, "old_recent": 0.50, "new_recent": 0.55}
    return decide(**scores | {"memory_mb": 200, "memory_limit_mb": 300} | overrides)


def test_a_model_better_on_the_recent_test_and_level_on_the_historical_one_is_accepted():
    result = decision()

    assert result.accepted
    assert result.reason  # le motif est toujours dit, accepté ou non


def test_a_model_that_improves_both_tests_is_accepted():
    assert decision(new_historical=0.70, new_recent=0.60).accepted


def test_equality_on_the_recent_test_is_a_refusal():
    result = decision(new_recent=0.50)

    assert not result.accepted
    assert "récent" in result.reason


def test_a_worse_recent_test_is_a_refusal():
    assert not decision(new_recent=0.40).accepted


def test_a_gain_of_one_ten_thousandth_on_the_recent_test_is_still_a_gain():
    assert decision(new_recent=0.5001).accepted


@pytest.mark.parametrize(
    ("old", "new"),
    [(0.80, 0.79), (0.70, 0.69), (0.5, 0.49), (0.6123, 0.6023)],  # des pertes de 0,01 pile, en flottants
)
def test_losing_exactly_one_hundredth_on_the_historical_test_is_accepted(old, new):
    assert decision(old_historical=old, new_historical=new).accepted


def test_losing_more_than_one_hundredth_on_the_historical_test_is_a_refusal():
    result = decision(old_historical=0.80, new_historical=0.789)

    assert not result.accepted
    assert "historique" in result.reason


def test_the_reason_names_every_criterion_that_fails():
    result = decision(old_historical=0.80, new_historical=0.70, new_recent=0.50)

    assert "historique" in result.reason
    assert "récent" in result.reason


@pytest.mark.parametrize("missing", [{"old_recent": None, "new_recent": None}, {"old_recent": None}])
def test_without_a_recent_test_the_model_is_refused_with_a_clear_reason(missing):
    result = decision(**missing)

    assert not result.accepted
    assert "pas de test récent" in result.reason


# --- premier modèle, sans prédécesseur ---


def first_decision(**overrides):
    return decide_first(**{"has_recent": True, "memory_mb": 200, "memory_limit_mb": 300} | overrides)


def test_a_first_model_has_no_score_to_beat():
    result = first_decision()

    assert result.accepted
    assert "pas de prédécesseur" in result.reason


def test_a_first_model_without_a_recent_test_is_refused():
    result = first_decision(has_recent=False)

    assert not result.accepted
    assert "pas de test récent" in result.reason


# --- mémoire : la même règle, avec ou sans prédécesseur ---

both = pytest.mark.parametrize("judge", [decision, first_decision])


def test_each_model_has_its_own_memory_limit():
    assert MEMORY_LIMITS_MB == {"classic": 300, "bert": 180}


@both
def test_a_model_over_its_memory_limit_is_refused(judge):
    result = judge(memory_mb=300.5)

    assert not result.accepted
    assert "mémoire" in result.reason


@both
def test_a_model_exactly_at_the_memory_limit_is_accepted(judge):
    assert judge(memory_mb=300).accepted


@both
def test_the_memory_limit_can_be_changed(judge):
    assert not judge(memory_mb=150, memory_limit_mb=100).accepted
    assert judge(memory_mb=350, memory_limit_mb=400).accepted


@both
@pytest.mark.parametrize("error", ["le processus de mesure a échoué", None])
def test_a_memory_that_was_not_measured_is_a_refusal_not_a_pass(judge, error):
    result = judge(memory_mb=None, memory_error=error)

    assert not result.accepted
    assert "mémoire non mesurée" in result.reason
    assert error is None or error in result.reason
