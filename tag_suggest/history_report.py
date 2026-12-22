"""`docs/historique-modeles.md` : l'historique des réentraînements, lisible, tiré de `metrics-history.jsonl`.

`render` est une fonction pure des lignes de l'historique, qui reste la source de vérité : mêmes lignes,
même fichier. `tag-suggest-retrain` le réécrit à chaque publication, avec une section par modèle
réentraîné, refus compris. Une ligne ancienne ou incomplète est rendue avec des `—`, sans erreur.

    uv run python -m tag_suggest.history_report    # le régénérer à la main
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tag_suggest import history, model_card
from tag_suggest.paths import HISTORY_FILE

REPORT_PATH = Path("docs") / "historique-modeles.md"  # à côté de l'historique, donc à la racine du repo
NOT_AVAILABLE = model_card.NOT_AVAILABLE
TESTS = (("historical_test", "historical", "Test historique"), ("recent_test", "recent", "Test récent"))

HEADER = """\
# Historique des modèles

> Fichier généré d'après `metrics-history.jsonl` par `tag-suggest-retrain` : ne le modifiez pas à la main.
> Pour le régénérer : `uv run python -m tag_suggest.history_report`.

Deux modèles sont réentraînés : le **modèle classique** (TF-IDF et régression logistique) et
**DistilBERT** (un BERT distillé, servi en ONNX). Chacun est comparé à son prédécesseur publié et jugé
seul : une section par modèle, la plus récente en premier.

Un modèle accepté (ou forcé) est publié sur le HF Hub ; il entre dans la révision déployée quand sa pull
request est mergée. Seules les exécutions qui ont publié au moins un modèle sont ici : le refus d'un modèle
y est noté quand l'autre a été publié, mais une exécution où tout est refusé n'y laisse aucune trace.

Comment lire les tableaux :

- **F1 micro** : entre 0 et 1, plus haut est meilleur.
- **Ancien** : le modèle publié au moment du réentraînement. **Nouveau** : le modèle réentraîné.
- **Référence** : un premier modèle n'a pas d'ancien ; il est comparé au modèle classique, à titre
  informatif. Aucun seuil de F1 ne lui est appliqué : la décision se prend au merge.
- **Test historique** : le test set du premier entraînement, figé. **Test récent** : un tirage figé de
  posts des 12 derniers mois.
- Les lignes « tags du modèle remplacé » ne comptent que les tags que l'ancien modèle connaissait ;
  elles sont informatives et n'entrent pas dans la décision.
"""


def report_path(history_file: str | Path) -> Path:
    """Le fichier généré qui va avec cet historique."""
    return Path(history_file).parent / REPORT_PATH


def write(history_file: str | Path) -> Path:
    """Réécrit le fichier d'après l'historique ; renvoie son chemin."""
    path = report_path(history_file)
    content = render(history.read_records(history_file))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8"))  # `\n` sur toutes les plateformes
    return path


def render(records: Sequence[dict[str, Any]]) -> str:
    """Tout le fichier Markdown, d'après les lignes de l'historique (dans l'ordre du fichier)."""
    lines = HEADER.split("\n")
    if not records:
        lines += ["Aucun réentraînement noté pour l'instant.", ""]
    for record in reversed(records):
        lines += _section(record)
    return "\n".join(lines)


def _section(record: dict[str, Any]) -> list[str]:
    date = record.get("date")
    title = date[:16].replace("T", " ") if date else "date inconnue"
    if record.get("model"):
        title += f", {model_card.label(record['model'])}"
    decision = model_card.verdict(record) if record.get("decision") else "décision non notée"
    reason = " ".join((record.get("reason") or NOT_AVAILABLE).split())  # sur une seule ligne

    reference = record.get("reference")
    vocabulary = record.get("vocabulary") or {}
    tags = NOT_AVAILABLE
    if vocabulary.get("new") is not None:
        tags = f"{vocabulary['new']} tags"
        if not reference:
            tags += f" (modèle remplacé : {vocabulary.get('old', NOT_AVAILABLE)})"
    peak = record.get("memory_peak_mb")
    memory = "non mesuré" if peak is None else f"{peak:.0f} Mo"
    if record.get("published_revision"):
        revision = f"`{record['published_revision']}`"
    else:
        revision = NOT_AVAILABLE if model_card.is_published(record) else "aucune (modèle non publié)"

    lines = [
        f"## {title} : {decision}",
        "",
        f"- Raison : {reason}",
        *_first_model(reference),
        f"- Vocabulaire : {tags}",
        f"- Pic mémoire : {memory}",
        f"- Révision publiée : {revision}",
        "",
        f"| F1 micro | Posts | {_compared_to(reference)} | Nouveau | Écart |",
        "|---|--:|--:|--:|--:|",
        *_rows({**record, "old": reference} if reference else record, ""),
    ]
    restricted = record.get("restricted_to_published_tags")
    if restricted:
        suffix = f", {restricted.get('tags', NOT_AVAILABLE)} tags du modèle remplacé"
        lines += _rows(restricted, suffix)
    return [*lines, ""]


def _first_model(reference: dict[str, Any] | None) -> list[str]:
    if not reference:
        return []
    return [f"- Premier modèle, sans prédécesseur : comparé au {model_card.reference_text(reference)}"]


def _compared_to(reference: dict[str, Any] | None) -> str:
    """Le titre de la colonne à laquelle le nouveau modèle est comparé."""
    if not reference:
        return "Ancien"
    return f"{model_card.label(reference.get('model', NOT_AVAILABLE), capitalized=True)} (référence)"


def _rows(scores: dict[str, Any], suffix: str) -> list[str]:
    """Une ligne par test, d'après `n_test`, `old` et `new` (de la ligne ou de sa partie restreinte)."""
    rows = []
    for key, count_key, label in TESTS:
        count = (scores.get("n_test") or {}).get(count_key)
        old, new = (((scores.get(side) or {}).get(key) or {}).get("f1_micro") for side in ("old", "new"))
        cells = [
            label + suffix,
            NOT_AVAILABLE if count is None else str(count),
            NOT_AVAILABLE if old is None else f"{old:.4f}",
            NOT_AVAILABLE if new is None else f"{new:.4f}",
            NOT_AVAILABLE if old is None or new is None else f"{new - old:+.4f}",
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return rows


def main() -> None:
    print(write(HISTORY_FILE))


if __name__ == "__main__":
    main()
