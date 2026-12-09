"""Suggère des tags pour un titre, avec un modèle entraîné par tag-suggest-train.

    tag-suggest-predict --model classic "How to declare a variable in python"
"""

from __future__ import annotations

import argparse

from tag_suggest.cli.train import K
from tag_suggest.models import MODEL_NAMES, ArtifactError, load_artifact
from tag_suggest.paths import ARTIFACTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("-k", type=int, default=K, help="nombre de tags suggérés")
    parser.add_argument("title", help="titre du post Stack Overflow")
    args = parser.parse_args()

    directory = ARTIFACTS_DIR / args.model
    if not directory.exists():
        parser.error(f"{directory} n'existe pas : lancez d'abord tag-suggest-train --model {args.model}")

    try:
        model = load_artifact(directory)
    except ArtifactError as error:
        parser.error(str(error))
    for rank, (tag, score) in enumerate(model.suggest([args.title], args.k)[0], start=1):
        print(f"{rank}. {tag}  {score:.3f}")


if __name__ == "__main__":
    main()
