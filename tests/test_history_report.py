"""`docs/historique-modeles.md` : le rendu, pur, des lignes de l'historique des métriques.

Les lignes sont écrites ici : rien n'est lu dans le dépôt du projet.
"""

from __future__ import annotations

import pytest

from tag_suggest import history, history_report


def scores(f1_micro: float) -> dict:
    return {"precision@3": 0.3, "recall@3": 0.4, "f1_micro": f1_micro, "f1_macro": 0.2}


def line(date: str, decision: str, **extra) -> dict:
    return {
        "date": date,
        "model": "classic",
        "n_test": {"historical": 386, "recent": 2000},
        "old": {"historical_test": scores(0.1), "recent_test": scores(0.2)},
        "new": {"historical_test": scores(0.15), "recent_test": scores(0.18)},
        "vocabulary": {"old": 50, "new": 1790},
        "restricted_to_published_tags": None,
        "memory_peak_mb": 246.8,
        "decision": decision,
        "reason": "une raison",
        "forced": False,
        "published_revision": None,
        **extra,
    }


def section(report: str, date: str) -> str:
    """La section d'un réentraînement, de son titre au titre suivant."""
    return next(part for part in report.split("\n## ") if part.startswith(date))


def test_the_report_says_it_is_generated_and_must_not_be_edited():
    report = history_report.render([])

    assert "généré" in report and "ne le modifiez pas" in report
    assert "Aucun réentraînement" in report


def test_the_newest_retraining_comes_first():
    report = history_report.render(
        [line("2025-11-02T10:00:00+01:00", "accepted"), line("2026-01-05T09:30:00+01:00", "refused")]
    )

    assert report.index("## 2026-01-05 09:30") < report.index("## 2025-11-02 10:00")


def test_each_section_names_its_model():
    date = "2026-01-05T09:30:00+01:00"

    report = history_report.render(
        [line(date, "accepted", published_revision="abc123"), line(date, "refused", model="bert")]
    )

    classic = section(report, "2026-01-05 09:30, modèle classique")
    assert classic.startswith("2026-01-05 09:30, modèle classique : accepté\n")
    assert "`abc123`" in classic
    bert = section(report, "2026-01-05 09:30, DistilBERT")
    assert bert.startswith("2026-01-05 09:30, DistilBERT : refusé\n")
    assert "aucune (modèle non publié)" in bert


def test_the_report_says_that_a_run_where_everything_is_refused_leaves_no_trace():
    header = " ".join(history_report.render([]).split())

    assert "Seules les exécutions qui ont publié au moins un modèle sont ici" in header


@pytest.mark.parametrize(
    ("candidate", "which"), [(True, "celui publié avec lui"), (False, "celui déjà publié")]
)
def test_a_first_model_is_compared_to_the_classic_model_and_the_report_says_so(candidate, which):
    reference = {
        "model": "classic",
        "candidate": candidate,
        "historical_test": scores(0.12),
        "recent_test": scores(0.19),
    }

    report = history_report.render(
        [
            line(
                "2026-01-05T09:30:00+01:00",
                "accepted",
                model="bert",
                old=None,
                reference=reference,
                vocabulary={"old": None, "new": 1790},
            )
        ]
    )

    part = section(report, "2026-01-05")
    assert part.startswith("2026-01-05 09:30, DistilBERT : premier modèle, sans prédécesseur\n")
    assert "sans prédécesseur" in part and which in part
    assert "Vocabulaire : 1790 tags\n" in part
    assert "| F1 micro | Posts | Modèle classique (référence) | Nouveau | Écart |" in part
    assert "| Test historique | 386 | 0.1200 | 0.1500 | +0.0300 |" in part
    assert "| Test récent | 2000 | 0.1900 | 0.1800 | -0.0100 |" in part


def test_each_retraining_gives_its_decision_scores_memory_and_published_revision():
    report = history_report.render(
        [line("2026-01-05T09:30:00+01:00", "accepted", published_revision="c18023a0ffff")]
    )

    part = section(report, "2026-01-05")
    assert part.startswith("2026-01-05 09:30, modèle classique : accepté\n")
    assert "Raison : une raison" in part
    assert "1790 tags (modèle remplacé : 50)" in part
    assert "247 Mo" in part
    assert "`c18023a0ffff`" in part
    assert "| Test historique | 386 | 0.1000 | 0.1500 | +0.0500 |" in part
    assert "| Test récent | 2000 | 0.2000 | 0.1800 | -0.0200 |" in part
    assert "tags du modèle remplacé |" not in part  # pas de scores restreints dans cette ligne


def test_a_refused_and_a_forced_retraining_are_told_apart():
    report = history_report.render(
        [
            line("2026-01-01T10:00:00+01:00", "refused"),
            line("2026-01-02T10:00:00+01:00", "refused", forced=True, published_revision="abc123"),
        ]
    )

    refused = section(report, "2026-01-01")
    assert refused.startswith("2026-01-01 10:00, modèle classique : refusé\n")
    assert "aucune (modèle non publié)" in refused
    forced = section(report, "2026-01-02")
    assert forced.startswith("2026-01-02 10:00, modèle classique : refusé, publié avec --force\n")
    assert "`abc123`" in forced


def test_the_scores_on_the_tags_of_the_replaced_model_are_given_when_the_line_has_them():
    restricted = {
        "tags": 50,
        "n_test": {"historical": 386, "recent": 1060},
        "old": {"historical_test": scores(0.45), "recent_test": scores(0.3)},
        "new": {"historical_test": scores(0.47), "recent_test": scores(0.43)},
    }

    report = history_report.render(
        [line("2026-01-05T09:30:00+01:00", "accepted", restricted_to_published_tags=restricted)]
    )

    assert "| Test historique, 50 tags du modèle remplacé | 386 | 0.4500 | 0.4700 | +0.0200 |" in report
    assert "| Test récent, 50 tags du modèle remplacé | 1060 | 0.3000 | 0.4300 | +0.1300 |" in report


def test_old_or_partial_lines_do_not_break_the_report():
    partial = {
        "date": "2025-01-01",
        "model": "classic",
        "decision": "refused",
        "new": {"historical_test": {"f1_micro": 0.5}, "recent_test": None},
        "old": None,
        "restricted_to_published_tags": {"tags": 50},
    }

    report = history_report.render([{}, partial])

    part = section(report, "2025-01-01")
    assert "| Test historique | — | — | 0.5000 | — |" in part
    assert "| Test récent | — | — | — | — |" in part
    assert "Pic mémoire : non mesuré" in part
    assert "## date inconnue : décision non notée" in report


def test_write_puts_the_report_in_docs_next_to_the_history(tmp_path):
    history_file = tmp_path / "metrics-history.jsonl"
    history.append_records(history_file, [line("2026-01-05T09:30:00+01:00", "accepted")])

    path = history_report.write(history_file)

    assert path == tmp_path / "docs" / "historique-modeles.md" == history_report.report_path(history_file)
    content = path.read_bytes()
    assert content.decode("utf-8") == history_report.render(history.read_records(history_file))
    assert b"\r" not in content
