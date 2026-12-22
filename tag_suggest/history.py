"""Historique des métriques (ADR-0016) : un fichier JSON Lines versionné dans le repo.

Une ligne par modèle réentraîné, refus compris, pour chaque exécution qui publie au moins un modèle ; une
exécution où tout est refusé n'en écrit aucune. Le fichier ne grossit que par ajout :
les lignes passées gardent leurs octets (le fichier est dans Git, un diff ne doit montrer que du neuf).
Les octets sont écrits tels quels, avec `\\n` comme fin de ligne sur toutes les plateformes.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class HistoryError(Exception):
    """Le fichier d'historique n'est pas du JSON Lines valide ; le message dit quelle ligne."""


def append_records(path: str | Path, records: Sequence[dict[str, Any]]) -> None:
    """Ajoute `records` à la fin du fichier, créé (avec son dossier) s'il n'existe pas."""
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode("utf-8")
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as existing:
            existing.seek(-1, 2)
            if existing.read(1) != b"\n":
                content = b"\n" + content  # une fin de ligne manquante est complétée, rien n'est réécrit
    with path.open("ab") as file:
        file.write(content)  # un seul appel : une interruption ne laisse pas de ligne à moitié écrite


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Lit toutes les lignes du fichier ; une liste vide s'il n'existe pas encore."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_bytes().decode("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError as error:
            raise HistoryError(f"{path} : ligne {number} illisible ({error})") from None
    return records
