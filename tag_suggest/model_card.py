"""La fiche du modèle sur le HF Hub (le `README.md` du repo des poids), tirée de l'historique (ADR-0016).

`render` est une fonction pure des lignes de `metrics-history.jsonl` : mêmes lignes, même fiche. Elle
est publiée dans le même commit que les poids, donc elle ne peut pas citer la révision de ce commit ; elle
donne ce qu'il faut pour juger le modèle : ses métriques sur les deux tests, la date et la révision de ses
données, et tout l'historique des réentraînements, refus compris. La fiche est entièrement générée : elle
est réécrite à chaque publication.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

MODEL = "classic"
METRIC_LABELS = (
    ("precision@3", "précision@3"),
    ("recall@3", "rappel@3"),
    ("f1_micro", "F1 micro"),
    ("f1_macro", "F1 macro"),
)
NOT_AVAILABLE = "—"


def is_published(record: dict[str, Any]) -> bool:
    """Un modèle accepté, ou refusé mais publié de force, est celui du repo ; un refus ne l'est pas."""
    return record.get("decision") == "accepted" or bool(record.get("forced"))


def verdict(record: dict[str, Any]) -> str:
    if record.get("decision") == "accepted":
        return "accepté"
    return "refusé, publié avec --force" if record.get("forced") else "refusé"


def _score(scores: dict[str, float] | None, name: str) -> str:
    return NOT_AVAILABLE if not scores else f"{scores[name]:.4f}"


def _day(moment: str | None) -> str:
    return NOT_AVAILABLE if not moment else moment[:10]


def _row(label: str, count: int | None, scores: dict[str, float] | None) -> str:
    cells = [label, NOT_AVAILABLE if count is None else str(count)]
    cells += [_score(scores, name) for name, _ in METRIC_LABELS]
    return "| " + " | ".join(cells) + " |"


def render(records: Sequence[dict[str, Any]]) -> str:
    """La fiche du repo des poids d'après l'historique (la dernière ligne publiée est le modèle actuel)."""
    published = [record for record in records if record.get("model") == MODEL and is_published(record)]
    if not published:
        raise ValueError("aucune ligne publiée dans l'historique : pas de fiche à écrire")
    current = published[-1]
    data = current.get("data", {})
    counts = current.get("n_test", {})
    header = "| Test | Posts | " + " | ".join(label for _, label in METRIC_LABELS) + " |"
    separator = "|" + "---|" * (2 + len(METRIC_LABELS))
    previous = current.get("old", {})

    lines = [
        "---",
        "library_name: scikit-learn",
        "pipeline_tag: text-classification",
        "tags:",
        "- stackoverflow",
        "- tag-suggestion",
        "- multi-label",
        "---",
        "",
        "# Suggestion de tags Stack Overflow : poids des modèles",
        "",
        "Les modèles suggèrent les 3 tags Stack Overflow les plus probables d'après le titre d'une "
        "question : "
        "le modèle classique (`classic/`, TF-IDF et régression logistique) et le modèle BERT (`bert/`, "
        "`bert-base-uncased` fine-tuné). Le dépôt de code épingle la révision déployée dans "
        "`models.lock.json`.",
        "",
        "Cette fiche est générée par `tag-suggest-retrain` d'après `metrics-history.jsonl` : elle est "
        "réécrite à chaque publication, ne la modifiez pas ici.",
        "",
        "## Modèle classique (`classic/`)",
        "",
        f"Entraîné le {_day(current.get('date'))} ({verdict(current)}).",
        "",
        f"- données : révision `{data.get('revision', NOT_AVAILABLE)}`, posts les plus récents du "
        f"{_day(data.get('newest_post'))} ;",
        f"- baseline : révision des poids `{current.get('baseline_revision') or NOT_AVAILABLE}` ;",
        f"- pic mémoire : {_memory(current)}.",
        "",
        header,
        separator,
        _row("historique", counts.get("historical"), current["new"]["historical_test"]),
        _row("récent", counts.get("recent"), current["new"]["recent_test"]),
        "",
        "Le test historique est le test set du premier entraînement, figé : il rend ce modèle comparable à "
        "tous les précédents. Le test récent est un tirage figé de posts des 12 derniers mois.",
        "",
        "Le modèle remplacé, sur les mêmes tests :",
        "",
        header,
        separator,
        _row("historique", counts.get("historical"), previous.get("historical_test")),
        _row("récent", counts.get("recent"), previous.get("recent_test")),
        "",
        "## Historique des réentraînements",
        "",
        "| Date | Décision | F1 micro historique | F1 micro récent | Posts jusqu'au | Révision des données |",
        "|---|---|---|---|---|---|",
    ]
    for record in reversed([record for record in records if record.get("model") == MODEL]):
        new = record.get("new", {})
        lines.append(
            "| "
            + " | ".join(
                [
                    _day(record.get("date")),
                    verdict(record),
                    _score(new.get("historical_test"), "f1_micro"),
                    _score(new.get("recent_test"), "f1_micro"),
                    _day(record.get("data", {}).get("newest_post")),
                    f"`{record.get('data', {}).get('revision', NOT_AVAILABLE)}`",
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## Modèle BERT (`bert/`)",
        "",
        "Le modèle BERT n'est pas réentraîné par `tag-suggest-retrain` : il n'est pas servi en production. "
        "Il reste tel qu'il a été publié ; ses métriques sont dans `bert/metrics.json`.",
        "",
    ]
    return "\n".join(lines)


def _memory(record: dict[str, Any]) -> str:
    peak = record.get("memory_peak_mb")
    return "non mesuré" if peak is None else f"{peak:.0f} Mo"
