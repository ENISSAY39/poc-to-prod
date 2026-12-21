"""Entraîne un suggesteur, l'évalue sur le test et sauvegarde l'artefact dans lab1/artifacts/<model>/.

    tag-suggest-train --model {classic,bert} [--data CSV | --dataset DOSSIER] [--output D] [--resume]

Par défaut, le CSV du lab 1 est découpé au hasard (80/10/10). Avec `--dataset`, l'entraînement
et la validation viennent d'un dataset préparé par `tag-suggest-prepare` (ADR-0016) et le test
est le test historique figé ; la révision des données est notée dans l'artefact. BERT y prend le
réglage du réentraînement (DistilBERT) et donne un artefact ONNX int8, servi sans torch.

Le modèle BERT écrit des checkpoints à chaque epoch dans checkpoints/bert/ ; `--resume` reprend
un entraînement interrompu depuis le dernier (ADR-0008).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from tag_suggest import data, prepare, training
from tag_suggest.models import MODEL_NAMES, ArtifactError
from tag_suggest.models.checkpoints import CheckpointError
from tag_suggest.paths import ARTIFACTS_DIR, CHECKPOINTS_DIR


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help=f"CSV du lab 1 (défaut : {data.DEFAULT_CSV})")
    source.add_argument(
        "--dataset",
        type=Path,
        help="dossier préparé par tag-suggest-prepare : entraînement, validation et test historique",
    )
    # Sans valeur par défaut ici : ces deux options ne valent que pour le CSV, et argparse
    # ne dit pas si l'utilisateur les a données.
    parser.add_argument(
        "--vocabulary-size",
        type=int,
        help=f"CSV : taille du vocabulaire (défaut : {data.DEFAULT_VOCABULARY_SIZE})",
    )
    parser.add_argument("--seed", type=int, help=f"CSV : graine du découpage (défaut : {data.DEFAULT_SEED})")
    parser.add_argument(
        "--output",
        type=Path,
        help="dossier de l'artefact (défaut : lab1/artifacts/<model>)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="bert : reprend depuis le dernier checkpoint (refusé si la configuration a changé)",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=CHECKPOINTS_DIR / "bert",
        help="bert : dossier des checkpoints (défaut : %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.resume and args.model != "bert":
        parser.error("--resume ne concerne que --model bert : le modèle classique n'a pas de checkpoint")
    if args.dataset is not None and (args.vocabulary_size is not None or args.seed is not None):
        parser.error(
            "--vocabulary-size et --seed ne valent que pour le CSV : un dataset préparé a son "
            "vocabulaire et sa graine de découpage"
        )

    if args.dataset is not None:
        try:
            dataset = prepare.read_dataset(args.dataset)
        except prepare.PrepareError as error:
            raise SystemExit(f"Erreur : {error}") from None
        seed, split_name, data_revision = dataset.seed, "train/val/test historique", dataset.revision
    else:
        seed = args.seed if args.seed is not None else data.DEFAULT_SEED
        dataset = data.load_dataset(
            args.data or data.DEFAULT_CSV, args.vocabulary_size or data.DEFAULT_VOCABULARY_SIZE, seed
        )
        split_name, data_revision = "train/val/test", None
    print(
        f"{len(dataset.vocabulary)} tags, couverture {dataset.coverage:.1%}, {split_name} = "
        f"{len(dataset.train)}/{len(dataset.val)}/{len(dataset.test)} posts"
    )
    if data_revision:
        print(f"  données : {data_revision}")

    output = args.output or ARTIFACTS_DIR / args.model
    try:
        trained = training.train_and_save(
            args.model,
            dataset,
            output,
            seed=seed,
            data_revision=data_revision,
            checkpoints_dir=args.checkpoints_dir,
            resume=args.resume,
        )
    except (ArtifactError, CheckpointError) as error:
        raise SystemExit(f"Erreur : {error}") from None

    for name, value in trained.results.items():
        print(f"  {name}: {value}")
    print(f"Sauvegardé dans {output}")


if __name__ == "__main__":
    main()
