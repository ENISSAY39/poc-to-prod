"""Logique pure de l'interface (sans réseau ni Streamlit) : fusion des résultats du batch avec le
fichier d'origine, et tableau des métriques de test."""

from __future__ import annotations

import io
import re

import pandas as pd

# Les lignes de résultat de l'API sont numérotées à partir de 1, la première ligne de données
# du fichier (hors en-tête) portant le numéro 1.
FIRST_ROW_NUMBER = 1

RESULT_COLUMNS = ["suggested_tags", "suggested_scores", "error"]
_METRIC_NAME = re.compile(r"^(precision@\d+|recall@\d+|f1_micro|f1_macro)$")


def detect_delimiter(header_line: str) -> str:
    """`;` ou `,`, d'après la seule ligne d'en-tête, hors guillemets ; `,` en cas d'égalité.

    Même règle que `tag_suggest.api.batch.detect_delimiter` : l'interface doit lire le fichier
    comme l'API, pour que les numéros de ligne coïncident. Dupliquée ici, car l'interface ne parle à
    l'API qu'en HTTP et n'importe pas son code.
    """
    counts = {",": 0, ";": 0}
    in_quotes = False
    for char in header_line:
        if char == '"':
            in_quotes = not in_quotes
        elif not in_quotes and char in counts:
            counts[char] += 1
    return ";" if counts[";"] > counts[","] else ","


def read_csv_text(content: bytes) -> pd.DataFrame:
    """Lit un CSV d'utilisateur en texte brut (UTF-8 avec ou sans BOM, séparateur `,` ou `;`).

    `keep_default_na=False` : un titre « NA » ou « null » reste du texte.
    """
    text = content.decode("utf-8-sig")
    lines = text.splitlines()
    separator = detect_delimiter(lines[0] if lines else "")
    return pd.read_csv(
        io.StringIO(text), sep=separator, dtype=str, keep_default_na=False, skip_blank_lines=False
    )


def merge_batch_results(original: bytes, rows: list[dict]) -> pd.DataFrame:
    """Rattache les résultats du batch aux lignes du fichier d'origine, par numéro de ligne.

    Les colonnes d'origine sont conservées ; on ajoute `suggested_tags`, `suggested_scores` et
    `error`. Une ligne sans résultat reste avec des valeurs vides.
    """
    merged = read_csv_text(original)
    for column in RESULT_COLUMNS:
        merged[column] = ""
    by_position = {row["row"] - FIRST_ROW_NUMBER: row for row in rows}
    for position, row in by_position.items():
        if not 0 <= position < len(merged):
            continue
        tags = row.get("tags") or []
        merged.loc[merged.index[position], RESULT_COLUMNS] = [
            "; ".join(item["tag"] for item in tags),
            "; ".join(f"{item['score']:.3f}" for item in tags),
            row.get("error") or "",
        ]
    return merged


def metrics_caption(models: dict, labels: dict[str, str]) -> str:
    """La légende du tableau des métriques : le nombre de tags que connaît chaque modèle (ADR-0017).

    Des modèles au vocabulaire différent n'ont pas les mêmes bonnes réponses : leurs chiffres ne se
    comparent pas directement, et la légende le dit.
    """
    sizes = {name: len((info or {}).get("vocabulary") or []) for name, info in models.items()}
    known = " ; ".join(f"{labels.get(name, name)} : {size}" for name, size in sizes.items())
    caption = f"Mesurées sur le test historique. Tags connus : {known}."
    if len(set(sizes.values())) > 1:
        caption += (
            " Les modèles n'ont pas le même vocabulaire, donc pas les mêmes bonnes réponses : "
            "ne comparez pas leurs chiffres directement."
        )
    return caption


def metrics_table(models: dict) -> pd.DataFrame:
    """Métriques de test par modèle (une ligne par modèle), d'après la réponse de `GET /api/models`.

    On ne garde que les métriques de suggestion (précision@k, rappel@k, F1) ; les hyperparamètres
    et les valeurs imbriquées du rapport d'entraînement sont ignorés.
    """
    table = {}
    for name, info in models.items():
        metrics = (info or {}).get("metrics") or {}
        table[name] = {
            key: value
            for key, value in metrics.items()
            if _METRIC_NAME.match(key) and isinstance(value, int | float)
        }
    return pd.DataFrame.from_dict(table, orient="index")
