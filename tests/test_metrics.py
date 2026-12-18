"""Métriques de suggestion, vérifiées sur un petit exemple calculé à la main."""

import pytest

from tag_suggest import metrics

# Post 1 : 1 bon tag sur 3 suggérés, 1 tag réel sur 2 retrouvé.
# Post 2 : 1 bon tag sur 3 suggérés, 1 tag réel sur 1 retrouvé.
TRUE_TAGS = [["a", "b"], ["c"]]
SUGGESTED = [["a", "c", "d"], ["c", "a", "b"]]
VOCABULARY = ["a", "b", "c", "d"]


def test_tags_only_removes_scores_and_keeps_order():
    assert metrics.tags_only([[("b", 0.9), ("a", 0.1)], []]) == [["b", "a"], []]


def test_precision_at_k():
    assert metrics.precision_at_k(TRUE_TAGS, SUGGESTED, 3) == pytest.approx(1 / 3)


def test_recall_at_k():
    assert metrics.recall_at_k(TRUE_TAGS, SUGGESTED, 3) == pytest.approx(0.75)


def test_only_the_top_k_suggestions_count():
    assert metrics.precision_at_k(TRUE_TAGS, SUGGESTED, 1) == 1.0
    assert metrics.recall_at_k(TRUE_TAGS, SUGGESTED, 1) == pytest.approx(0.75)


def test_f1_micro_adds_up_counts_over_all_tags():
    # 2 vrais positifs, 4 faux positifs, 1 faux négatif.
    assert metrics.f1_micro(TRUE_TAGS, SUGGESTED, 3) == pytest.approx(4 / 9)


def test_f1_macro_averages_the_f1_of_each_tag():
    # a et c : 2/3 ; b et d : 0.
    assert metrics.f1_macro(TRUE_TAGS, SUGGESTED, VOCABULARY, 3) == pytest.approx(1 / 3)


def test_f1_macro_counts_an_unseen_vocabulary_tag_as_zero():
    assert metrics.f1_macro([["a"]], [["a"]], ["a", "z"], 3) == pytest.approx(0.5)


def test_evaluate_returns_the_four_metrics_of_the_lab():
    assert metrics.evaluate(TRUE_TAGS, SUGGESTED, VOCABULARY, 3) == pytest.approx(
        {"precision@3": 1 / 3, "recall@3": 0.75, "f1_micro": 4 / 9, "f1_macro": 1 / 3}
    )


@pytest.mark.parametrize("metric", [metrics.precision_at_k, metrics.recall_at_k, metrics.f1_micro])
def test_different_lengths_are_rejected(metric):
    with pytest.raises(ValueError, match="2 listes"):
        metric(TRUE_TAGS, SUGGESTED[:1])


@pytest.mark.parametrize("metric", [metrics.precision_at_k, metrics.recall_at_k, metrics.f1_micro])
def test_no_post_is_rejected(metric):
    with pytest.raises(ValueError, match="aucun post"):
        metric([], [])


def test_recall_rejects_a_post_without_true_tag():
    with pytest.raises(ValueError, match="sans tag réel"):
        metrics.recall_at_k([[]], [["a"]])
