"""La fiche des modèles sur le HF Hub (le `README.md` du repo des poids), tirée de l'historique (ADR-0016).

`render` est une fonction pure des lignes de `metrics-history.jsonl` : mêmes lignes, même fiche. Elle
est publiée dans le même commit que les poids, donc elle ne peut pas citer la révision de ce commit ; elle
donne ce qu'il faut pour juger chaque modèle : ses métriques sur les deux tests, la date et la révision de
ses données, et tout l'historique des réentraînements, refus compris. Chaque modèle a sa section, d'après
sa dernière ligne **publiée** : un refus n'y change rien, le modèle en place reste décrit. La fiche est
entièrement générée : elle est réécrite à chaque publication.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

# Les noms affichés, dans l'ordre des sections ; partagés avec le réentraînement, la PR et le rapport.
LABELS = {"classic": "modèle classique", "bert": "DistilBERT"}
METRIC_LABELS = (
    ("precision@3", "précision@3"),
    ("recall@3", "rappel@3"),
    ("f1_micro", "F1 micro"),
    ("f1_macro", "F1 macro"),
)
NOT_AVAILABLE = "—"
HEADER = "| Test | Posts | " + " | ".join(label for _, label in METRIC_LABELS) + " |"
SEPARATOR = "|" + "---|" * (2 + len(METRIC_LABELS))


def label(model: str, *, capitalized: bool = False) -> str:
    """Le nom affiché d'un modèle ; son nom tel quel s'il est inconnu."""
    text = LABELS.get(model, model)
    return text[:1].upper() + text[1:] if capitalized else text


def is_published(record: dict[str, Any]) -> bool:
    """Un modèle accepté, ou refusé mais publié de force, est celui du repo ; un refus ne l'est pas."""
    return record.get("decision") == "accepted" or bool(record.get("forced"))


def is_first(record: dict[str, Any]) -> bool:
    """Un premier modèle, sans prédécesseur : `old` est noté, et vaut `null`."""
    return "old" in record and record["old"] is None


def verdict(record: dict[str, Any]) -> str:
    """La décision en quelques mots ; `retrain.verdict_text` dit la même chose d'un résultat."""
    if record.get("decision") == "accepted":
        return "premier modèle, sans prédécesseur" if is_first(record) else "accepté"
    return "refusé, publié avec --force" if record.get("forced") else "refusé"


def reference_text(reference: dict[str, Any]) -> str:
    """Le modèle auquel un premier modèle est comparé : lequel, et celui de quelle publication."""
    which = "celui publié avec lui" if reference.get("candidate") else "celui déjà publié"
    return f"{label(reference.get('model', NOT_AVAILABLE))} ({which})"


def _score(scores: dict[str, float] | None, name: str) -> str:
    return NOT_AVAILABLE if not scores else f"{scores[name]:.4f}"


def _day(moment: str | None) -> str:
    return NOT_AVAILABLE if not moment else moment[:10]


def _row(name: str, count: int | None, scores: dict[str, float] | None) -> str:
    cells = [name, NOT_AVAILABLE if count is None else str(count)]
    cells += [_score(scores, metric) for metric, _ in METRIC_LABELS]
    return "| " + " | ".join(cells) + " |"


def _table(scores: dict[str, Any], counts: dict[str, int]) -> list[str]:
    """Les métriques d'un modèle sur les deux tests, suivies d'une ligne vide."""
    return [
        HEADER,
        SEPARATOR,
        _row("historique", counts.get("historical"), scores.get("historical_test")),
        _row("récent", counts.get("recent"), scores.get("recent_test")),
        "",
    ]


def render(records: Sequence[dict[str, Any]]) -> str:
    """La fiche du repo des poids d'après l'historique, lignes de cette publication comprises."""
    published = {
        record["model"]: record for record in records if record.get("model") and is_published(record)
    }
    if not published:
        raise ValueError("aucune ligne publiée dans l'historique : pas de fiche à écrire")
    bert = (
        "DistilBERT (`bert/`, `distilbert-base-uncased` fine-tuné, en ONNX int8)"
        if "bert" in published
        else "un modèle BERT (`bert/`, `bert-base-uncased` fine-tuné)"
    )

    lines = [
        "---",
        "pipeline_tag: text-classification",
        "tags:",
        "- scikit-learn",
        "- onnx" if "bert" in published else "- transformers",
        "- stackoverflow",
        "- tag-suggestion",
        "- multi-label",
        "---",
        "",
        "# Suggestion de tags Stack Overflow : poids des modèles",
        "",
        "Les modèles suggèrent les 3 tags Stack Overflow les plus probables d'après le titre d'une "
        f"question : le modèle classique (`classic/`, TF-IDF et régression logistique) et {bert}. Le dépôt "
        "de code épingle la révision déployée dans `models.lock.json`.",
        "",
        "Cette fiche est générée par `tag-suggest-retrain` d'après `metrics-history.jsonl` : elle est "
        "réécrite à chaque publication, ne la modifiez pas ici.",
        "",
        "Pour lire les tableaux : le test historique est le test set du premier entraînement, figé ; il rend "
        "un modèle comparable à tous les précédents. Le test récent est un tirage figé de posts des 12 "
        "derniers mois. Les bonnes réponses d'un post sont ses tags présents dans le vocabulaire du nouveau "
        "modèle ; le F1 macro, moyenne sur tout ce vocabulaire, y compte 0 pour les tags absents du test.",
        "",
        *_classic_section(published.get("classic")),
        *_bert_section(published.get("bert")),
        "## Historique des réentraînements",
        "",
        "Un modèle refusé n'est pas publié : son dossier garde le modèle précédent. Une exécution où tout "
        "est refusé n'est pas notée.",
        "",
        "| Date | Modèle | Décision | Tags | F1 micro historique | F1 micro récent | Posts jusqu'au | "
        "Révision des données |",
        "|---|---|---|---|---|---|---|---|",
        *(_history_row(record) for record in reversed(records) if record.get("model")),
        "",
    ]
    return "\n".join(lines)


def _classic_section(current: dict[str, Any] | None) -> list[str]:
    lines = ["## Modèle classique (`classic/`)", ""]
    if current is None:
        return [
            *lines,
            "Publié avant le premier réentraînement noté dans l'historique : ses métriques sont dans "
            "`classic/metrics.json`.",
            "",
        ]
    return lines + _description(current)


def _bert_section(current: dict[str, Any] | None) -> list[str]:
    if current is None:
        return [
            "## Ancien BERT (`bert/`)",
            "",
            "Aucun DistilBERT n'a encore été publié : `bert/` contient toujours l'ancien `bert-base-uncased` "
            "fine-tuné sur 50 tags, tel qu'il a été publié. Il n'est pas servi en production, et ses "
            "métriques (`bert/metrics.json`), mesurées sur ces 50 tags, ne se comparent pas à celles de "
            "cette fiche.",
            "",
        ]
    return ["## DistilBERT (`bert/`)", "", *_description(current)]


def _description(record: dict[str, Any]) -> list[str]:
    """Le modèle en place d'après sa ligne : d'où il vient, ses métriques, et à quoi il a été comparé."""
    data, counts = record.get("data", {}), record.get("n_test", {})
    baseline = (
        "aucun prédécesseur"
        if is_first(record)
        else f"révision des poids `{record.get('baseline_revision') or NOT_AVAILABLE}`"
    )
    lines = [
        f"Entraîné le {_day(record.get('date'))} ({verdict(record)}).",
        "",
        f"- vocabulaire : {_vocabulary(record)} ;",
        f"- données : révision `{data.get('revision', NOT_AVAILABLE)}`, posts les plus récents du "
        f"{_day(data.get('newest_post'))} ;",
        f"- baseline : {baseline} ;",
        f"- pic mémoire : {_memory(record)}.",
        "",
        *_table(record["new"], counts),
    ]
    reference = record.get("reference")
    if reference:
        return [
            *lines,
            "Premier modèle de son type, il n'a pas de prédécesseur : aucun seuil de F1 ne lui a été "
            "appliqué, c'est le merge de la pull request qui décide. À titre informatif, le "
            f"{reference_text(reference)}, sur les mêmes tests :",
            "",
            *_table(reference, counts),
        ]
    return [
        *lines,
        "Le modèle remplacé, sur les mêmes tests :",
        "",
        *_table(record.get("old") or {}, counts),
        *_restricted(record),
    ]


def _history_row(record: dict[str, Any]) -> str:
    new, data = record.get("new", {}), record.get("data", {})
    cells = [
        _day(record.get("date")),
        label(record["model"]),
        verdict(record),
        str(record.get("vocabulary", {}).get("new", NOT_AVAILABLE)),
        _score(new.get("historical_test"), "f1_micro"),
        _score(new.get("recent_test"), "f1_micro"),
        _day(data.get("newest_post")),
        f"`{data.get('revision', NOT_AVAILABLE)}`",
    ]
    return "| " + " | ".join(cells) + " |"


def _vocabulary(record: dict[str, Any]) -> str:
    vocabulary = record.get("vocabulary")
    if not vocabulary:
        return NOT_AVAILABLE
    text = f"{vocabulary['new']} tags"
    if vocabulary.get("old") is not None:
        text += f" (le modèle remplacé en connaissait {vocabulary['old']})"
    if vocabulary.get("min_tag_examples"):
        text += f", ceux qui ont au moins {vocabulary['min_tag_examples']} posts d'entraînement"
    return text


def _restricted(record: dict[str, Any]) -> list[str]:
    """Le tableau restreint aux tags du modèle remplacé, quand il y en a un."""
    restricted = record.get("restricted_to_published_tags")
    if not restricted:
        return []
    return [
        f"Sur les seuls {restricted['tags']} tags du modèle remplacé (à titre informatif), le nouveau modèle "
        "puis le remplacé :",
        "",
        *_table(restricted["new"], restricted["n_test"]),
        *_table(restricted["old"], restricted["n_test"]),
    ]


def _memory(record: dict[str, Any]) -> str:
    peak = record.get("memory_peak_mb")
    return "non mesuré" if peak is None else f"{peak:.0f} Mo"
