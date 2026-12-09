"""Génère le fichier d'exemple `sample_titles.csv` : les titres du test set, une colonne `title`.

Le CSV du lab n'est pas dans l'image Docker : le fichier généré est versionné et servi tel quel par
l'interface. À régénérer seulement si le test set change :

    uv run python -m tag_suggest.ui.sample
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from tag_suggest.paths import ARTIFACTS_DIR, DEFAULT_CSV

SAMPLE_PATH = Path(__file__).parent / "sample_titles.csv"


def build_sample_titles(
    csv_path: Path = DEFAULT_CSV,
    test_post_ids_path: Path = ARTIFACTS_DIR / "classic" / "test_post_ids.json",
    output_path: Path = SAMPLE_PATH,
) -> int:
    """Écrit les titres des posts du test set (dans l'ordre de `test_post_ids.json`). Renvoie leur nombre."""
    post_ids = json.loads(Path(test_post_ids_path).read_text(encoding="utf-8"))
    # keep_default_na=False : le tag « null » existe, et un titre « NA » doit rester du texte.
    posts = pd.read_csv(csv_path, keep_default_na=False)
    titles = posts.drop_duplicates("post_id").set_index("post_id")["title"]
    sample = pd.DataFrame({"title": titles.loc[post_ids].to_numpy()})
    sample.to_csv(output_path, index=False, encoding="utf-8", lineterminator="\n")
    return len(sample)


def main() -> None:
    count = build_sample_titles()
    print(f"{count} titres écrits dans {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
