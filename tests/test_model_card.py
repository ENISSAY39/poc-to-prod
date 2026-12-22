"""La fiche du repo des poids : le rendu, pur, des lignes de l'historique des métriques.

Les lignes sont écrites ici, à la forme de `metrics-history.jsonl` : la plus ancienne n'a pas de champ
`reference`, un premier modèle a `old: null` et une `reference`.
"""

from __future__ import annotations

import pytest

from tag_suggest import model_card


def scores(f1_micro: float) -> dict:
    return {"precision@3": 0.3, "recall@3": 0.4, "f1_micro": f1_micro, "f1_macro": 0.2}


def pair(historical: float, recent: float) -> dict:
    return {"historical_test": scores(historical), "recent_test": scores(recent)}


def line(model: str = "classic", decision: str = "accepted", **extra) -> dict:
    """Une ligne d'un modèle qui a un prédécesseur."""
    return {
        "date": "2026-12-20T10:00:00+01:00",
        "model": model,
        "data": {"revision": "sha256:data", "newest_post": "2026-12-14"},
        "baseline_revision": "aaaa1111",
        "n_test": {"historical": 386, "recent": 1904},
        "old": pair(0.1111, 0.1222),
        "new": pair(0.4111, 0.4222),
        "vocabulary": {"old": 50, "new": 1790, "min_tag_examples": 10, "lost": []},
        "restricted_to_published_tags": None,
        "memory_peak_mb": 246.8,
        "decision": decision,
        "reason": "une raison",
        "forced": False,
        "published_revision": None,
        **extra,
    }


def first_bert(decision: str = "accepted", candidate: bool = True, **extra) -> dict:
    """La ligne d'un premier DistilBERT : pas de prédécesseur, le modèle classique comme référence."""
    return line(
        "bert",
        decision,
        old=None,
        reference={"model": "classic", "candidate": candidate, **pair(0.4333, 0.4444)},
        vocabulary={"old": None, "new": 1790, "min_tag_examples": 10, "lost": []},
        **{"new": pair(0.4555, 0.4666), **extra},
    )


def section(card: str, title: str) -> str:
    """Une section de la fiche, de son titre au titre suivant."""
    return next(part for part in card.split("\n## ") if part.startswith(title))


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (line(), "accepté"),
        (line(decision="refused"), "refusé"),
        (line(decision="refused", forced=True), "refusé, publié avec --force"),
        (first_bert(), "premier modèle, sans prédécesseur"),
        (first_bert("refused"), "refusé"),
        (first_bert("refused", forced=True), "refusé, publié avec --force"),
    ],
)
def test_the_verdict_of_a_line(record, expected):
    assert model_card.verdict(record) == expected


def test_each_model_has_its_own_section_drawn_from_its_own_last_published_line():
    card = model_card.render([line(), line("bert", new=pair(0.4777, 0.4888))])

    classic, bert = section(card, "Modèle classique (`classic/`)"), section(card, "DistilBERT (`bert/`)")
    assert "0.4111" in classic and "0.4222" in classic and "0.4777" not in classic
    assert "0.4777" in bert and "0.4888" in bert and "0.4111" not in bert
    for part in (classic, bert):
        assert "Le modèle remplacé" in part and "0.1111" in part


def test_a_refusal_does_not_replace_the_section_of_the_model_in_place_but_is_in_the_history_table():
    card = model_card.render(
        [
            line("bert", new=pair(0.4777, 0.4888)),
            line(date="2027-01-20T10:00:00+01:00"),
            line("bert", "refused", date="2027-01-20T10:00:00+01:00", new=pair(0.3001, 0.3002)),
        ]
    )

    bert = section(card, "DistilBERT (`bert/`)")
    assert "0.4777" in bert and "0.3001" not in bert
    table = section(card, "Historique des réentraînements")
    assert "| 2027-01-20 | DistilBERT | refusé | 1790 | 0.3001 | 0.3002 |" in table
    assert "| 2027-01-20 | modèle classique | accepté |" in table
    assert "| 2026-12-20 | DistilBERT | accepté | 1790 | 0.4777 | 0.4888 |" in table


@pytest.mark.parametrize(
    ("candidate", "which"), [(True, "celui publié avec lui"), (False, "celui déjà publié")]
)
def test_a_first_distilbert_is_shown_next_to_the_classic_model_without_a_threshold(candidate, which):
    card = model_card.render([line(), first_bert(candidate=candidate)])

    bert = section(card, "DistilBERT (`bert/`)")
    assert "0.4555" in bert and "0.4666" in bert
    assert "0.4333" in bert and "0.4444" in bert  # la référence
    assert which in bert
    assert "aucun seuil de F1" in bert
    assert "Le modèle remplacé" not in bert and "None" not in bert
    assert "- vocabulaire : 1790 tags, ceux qui ont au moins 10 posts d'entraînement ;" in bert


@pytest.mark.parametrize("bert_lines", [[], [first_bert("refused")]])
def test_until_a_distilbert_is_published_the_card_says_bert_is_the_old_model(bert_lines):
    card = model_card.render([line(), *bert_lines])

    bert = section(card, "Ancien BERT (`bert/`)")
    assert "`bert-base-uncased`" in bert and "50 tags" in bert
    assert "n'est pas servi en production" in bert
    assert "0.4555" not in bert  # rien du DistilBERT refusé
    assert "distilbert-base-uncased" not in card and "- onnx" not in card


def test_the_metadata_covers_both_models():
    card = model_card.render([line(), first_bert()])

    front_matter = card.split("---\n")[1]
    assert "library_name" not in front_matter  # deux bibliothèques : ce sont des tags
    assert "- scikit-learn\n" in front_matter and "- onnx\n" in front_matter
    assert "- transformers\n" not in front_matter


def test_a_distilbert_can_be_published_before_any_line_about_the_classic_model():
    card = model_card.render([first_bert(candidate=False), line(decision="refused")])

    classic = section(card, "Modèle classique (`classic/`)")
    assert "`classic/metrics.json`" in classic
    assert "0.4111" not in classic  # le modèle refusé n'est pas celui du repo


def test_without_any_published_model_there_is_no_card():
    with pytest.raises(ValueError, match="aucune ligne publiée"):
        model_card.render([line(decision="refused")])
