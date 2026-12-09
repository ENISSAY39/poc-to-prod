"""Télécharge les poids à la révision épinglée dans models.lock.json (étape de build de l'image).

Ce script n'importe pas le package `tag_suggest` : il ne dépend que de `huggingface_hub`,
ce qui permet de garder la couche des poids indépendante du code (le code change souvent,
les poids rarement). Il fait la même chose que `tag-suggest-download` (ADR-0003).

    python download_weights.py models.lock.json /artifacts
"""

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_NAMES = ("classic", "bert")


def main(lock_path: str, dest: str) -> None:
    pin = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    repo_id, revision = pin["repo_id"], pin.get("revision")
    if not revision:
        sys.exit(
            f"erreur : aucune révision épinglée dans {lock_path}. Publiez les poids puis épinglez-les "
            "(tag-suggest-publish --pin), ou construisez avec --build-arg ARTIFACTS_SOURCE=local "
            "(vérification locale uniquement), voir README."
        )
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=[f"{name}/*" for name in MODEL_NAMES],
        local_dir=dest,
    )
    # Lue au démarrage du conteneur : révision annoncée par l'API.
    (Path(dest) / "REVISION").write_text(revision + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
