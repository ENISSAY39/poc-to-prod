"""Entraîne un suggesteur, l'évalue sur le test et sauvegarde l'artefact dans lab1/artifacts/<model>/.

    tag-suggest-train --model {classic,bert} [--data CSV | --dataset DOSSIER] [--output D] [--resume]

Par défaut, le CSV du lab 1 est découpé au hasard (80/10/10). Avec `--dataset`, l'entraînement
et la validation viennent d'un dataset préparé par `tag-suggest-prepare` (ADR-0016) et le test
est le test historique figé ; la révision des données est notée dans l'artefact.

Le modèle BERT écrit des checkpoints à chaque epoch dans checkpoints/bert/ ; `--resume` reprend
un entraînement interrompu depuis le dernier (ADR-0008).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from tag_suggest import data, metrics, prepare
from tag_suggest.models import MODEL_NAMES, suggester_class
from tag_suggest.models.checkpoints import CheckpointError
from tag_suggest.paths import ARTIFACTS_DIR, CHECKPOINTS_DIR

K = 3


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

    model = suggester_class(args.model)(dataset.vocabulary)
    # Seul BERT écrit des checkpoints.
    options = {"checkpoint_dir": args.checkpoints_dir, "resume": args.resume} if args.model == "bert" else {}
    try:
        model.fit(
            dataset.train["title"].tolist(),
            dataset.train["tags"].tolist(),
            dataset.val["title"].tolist(),
            dataset.val["tags"].tolist(),
            **options,
        )
    except CheckpointError as error:
        raise SystemExit(f"Erreur : {error}") from None

    suggested = metrics.tags_only(model.suggest(dataset.test["title"].tolist(), K))
    results = {
        **metrics.evaluate(dataset.test["tags"].tolist(), suggested, dataset.vocabulary, K),
        **model.summary(),
        "coverage": dataset.coverage,
        "vocabulary_size": len(dataset.vocabulary),
        "seed": seed,
        **({"data_revision": data_revision} if data_revision else {}),
        "n_train": len(dataset.train),
        "n_val": len(dataset.val),
        "n_test": len(dataset.test),
    }

    output = args.output or ARTIFACTS_DIR / args.model
    # Modèle + manifeste (vocabulaire, versions, date, commit, révision des données).
    model.save(output, data_revision=data_revision)
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Permet de vérifier que deux modèles ont été évalués sur le même test set.
    test_ids = sorted(int(i) for i in dataset.test["post_id"])
    (output / "test_post_ids.json").write_text(json.dumps(test_ids), encoding="utf-8")

    for name, value in results.items():
        print(f"  {name}: {value}")
    print(f"Sauvegardé dans {output}")


if __name__ == "__main__":
    main()
