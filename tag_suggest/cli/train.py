"""Entraîne un suggesteur, l'évalue sur le test et sauvegarde l'artefact dans lab1/artifacts/<model>/.

    tag-suggest-train --model {classic,bert} [--resume]

Le modèle BERT écrit des checkpoints à chaque epoch dans checkpoints/bert/ ; `--resume` reprend
un entraînement interrompu depuis le dernier (ADR-0008).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tag_suggest import data, metrics
from tag_suggest.models import MODEL_NAMES, suggester_class
from tag_suggest.models.checkpoints import CheckpointError
from tag_suggest.paths import ARTIFACTS_DIR, CHECKPOINTS_DIR

K = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--data", type=Path, default=data.DEFAULT_CSV)
    parser.add_argument("--vocabulary-size", type=int, default=data.DEFAULT_VOCABULARY_SIZE)
    parser.add_argument("--seed", type=int, default=data.DEFAULT_SEED)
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
    args = parser.parse_args()
    if args.resume and args.model != "bert":
        parser.error("--resume ne concerne que --model bert : le modèle classique n'a pas de checkpoint")

    dataset = data.load_dataset(args.data, args.vocabulary_size, args.seed)
    print(
        f"{len(dataset.vocabulary)} tags, couverture {dataset.coverage:.1%}, "
        f"train/val/test = {len(dataset.train)}/{len(dataset.val)}/{len(dataset.test)} posts"
    )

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
        "seed": args.seed,
        "n_train": len(dataset.train),
        "n_val": len(dataset.val),
        "n_test": len(dataset.test),
    }

    output = ARTIFACTS_DIR / args.model
    model.save(output)  # modèle + manifeste (vocabulaire, versions, date, commit)
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Permet de vérifier que deux modèles ont été évalués sur le même test set.
    test_ids = sorted(int(i) for i in dataset.test["post_id"])
    (output / "test_post_ids.json").write_text(json.dumps(test_ids), encoding="utf-8")

    for name, value in results.items():
        print(f"  {name}: {value}")
    print(f"Sauvegardé dans {output}")


if __name__ == "__main__":
    main()
