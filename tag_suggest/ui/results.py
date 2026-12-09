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


def read_csv_text(content: bytes) -> pd.DataFrame:
    """Lit un CSV d'utilisateur en texte brut (UTF-8 avec ou sans BOM, séparateur `,` ou `;`).

    `keep_default_na=False` : un titre « NA » ou « null » reste du texte.
    """
    text = content.decode("utf-8-sig")
    header = text.split("\n", 1)[0]
    separator = ";" if header.count(";") > header.count(",") else ","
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
