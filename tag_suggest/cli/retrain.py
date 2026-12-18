"""Réentraîne les modèles, les compare aux modèles publiés et décide pour chacun, sans rien publier.

    tag-suggest-retrain [--model {classic,bert} ...] [--dataset DOSSIER | --download-dataset]
                        [--work-dir D] [--resume] [--memory-limit-mb N] [--history FICHIER]

Pour chaque modèle (les deux par défaut), la commande télécharge le modèle publié à la révision épinglée
dans `models.lock.json` (sans token), entraîne un nouveau modèle sur le dataset préparé (ADR-0016), les
évalue tous deux sur les mêmes test sets (historique et récent), affiche le tableau ancien contre nouveau,
applique le seuil d'acceptation et ajoute une ligne par modèle à l'historique des métriques. Chaque
modèle est accepté ou refusé séparément.

Le dataset est un dossier local (défaut : data/dataset/, fait par `tag-suggest-prepare`) ; avec
`--download-dataset`, il est d'abord téléchargé du Hub à la révision épinglée (token requis). Les modèles
publiés et les nouveaux artefacts vont dans le dossier de travail (défaut : data/retrain/), jamais dans
lab1/artifacts/. Les checkpoints BERT sont ceux de `tag-suggest-train` ; `--resume` reprend un entraînement
BERT interrompu (ADR-0008).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from huggingface_hub.errors import HfHubHTTPError

from tag_suggest import acceptance, dataset_hub, history, hub, prepare, retrain
from tag_suggest.models import MODEL_NAMES
from tag_suggest.models.bert import Hyperparameters
from tag_suggest.models.checkpoints import CheckpointError
from tag_suggest.paths import CHECKPOINTS_DIR, DATASET_DIR, HISTORY_FILE, RETRAIN_DIR

# Ce que la commande explique par un message (« Erreur : ... »), sans trace d'appels.
EXPECTED_ERRORS = (
    retrain.RetrainError,
    hub.HubError,
    prepare.PrepareError,
    CheckpointError,
    history.HistoryError,
)
PUBLISHED_DIRNAME = "published"  # <work-dir>/published/<modèle> : les modèles publiés téléchargés
CANDIDATES_DIRNAME = "candidates"  # <work-dir>/candidates/<modèle> : les nouveaux artefacts


def _bert_hyperparameters(pretrained: str | None, max_epochs: int | None) -> Hyperparameters | None:
    given = {"pretrained": pretrained, "max_epochs": max_epochs}
    overrides = {name: value for name, value in given.items() if value is not None}
    return Hyperparameters(**overrides) if overrides else None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tag-suggest-retrain", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--model",
        action="append",
        choices=MODEL_NAMES,
        help="modèle à réentraîner, répétable (défaut : les deux)",
    )
    parser.add_argument(
        "--dataset", type=Path, default=DATASET_DIR, help="dossier du dataset préparé (défaut : %(default)s)"
    )
    parser.add_argument(
        "--download-dataset",
        action="store_true",
        help="télécharge d'abord le dataset à la révision épinglée du Hub dans --dataset (token requis)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=RETRAIN_DIR,
        help="modèles publiés et nouveaux artefacts (défaut : %(default)s)",
    )
    parser.add_argument(
        "--pin-file",
        type=Path,
        default=hub.PIN_FILE,
        help="fichier d'épinglage des poids (défaut : %(default)s)",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=HISTORY_FILE,
        help="historique des métriques, versionné (défaut : %(default)s)",
    )
    parser.add_argument(
        "--memory-limit-mb",
        type=float,
        default=acceptance.MEMORY_LIMIT_MB,
        help="classique : pic mémoire maximal, en Mo (défaut : %(default)s)",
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
    parser.add_argument(
        "--bert-pretrained",
        help="bert : modèle de départ, nom du Hub ou dossier local (défaut : bert-base-uncased), essais",
    )
    parser.add_argument(
        "--bert-max-epochs", type=int, help="bert : nombre maximal d'epochs (défaut : 20), pour les essais"
    )
    args = parser.parse_args(argv)
    models = retrain.selected_models(args.model, MODEL_NAMES)
    if args.resume and "bert" not in models:
        parser.error("--resume ne concerne que le modèle bert : le modèle classique n'a pas de checkpoint")

    try:
        _run(args, models)
    except EXPECTED_ERRORS as error:
        raise SystemExit(f"Erreur : {error}") from None
    except HfHubHTTPError as error:
        raise SystemExit(
            f"Erreur du Hub : {error}\nVérifiez votre connexion et, pour le dataset, votre token (HF_TOKEN)."
        ) from None


def _run(args: argparse.Namespace, models: list[str]) -> None:
    if args.download_dataset:
        dataset_hub.download(args.dataset, args.pin_file)
    dataset = prepare.read_dataset(args.dataset)
    print(
        f"dataset {dataset.revision} : {len(dataset.train)} posts d'entraînement, {len(dataset.val)} de "
        f"validation, test historique {len(dataset.test)}, test récent {len(dataset.recent)}"
    )
    if not len(dataset.recent):
        print("  pas de test récent : aucun modèle ne pourra être accepté (voir tag-suggest-collect)")

    # Les modèles publiés d'abord : sans eux, rien à comparer, autant l'apprendre avant l'entraînement.
    baseline = hub.read_pin(args.pin_file)
    # Lu tôt, comme les poids : une erreur d'épinglage ne doit pas coûter un entraînement.
    dataset_hub_revision = hub.read_dataset_pin(args.pin_file).revision
    published_dir = args.work_dir / PUBLISHED_DIRNAME
    hub.download(published_dir, args.pin_file, models=models)
    print(f"modèles publiés de la révision {baseline.revision} téléchargés dans {published_dir}")

    hyperparameters = _bert_hyperparameters(args.bert_pretrained, args.bert_max_epochs)
    outcomes = []
    for model in models:
        print(f"\n== {model} ==")
        outcome = retrain.retrain_model(
            model,
            dataset,
            published_dir=published_dir,
            candidates_dir=args.work_dir / CANDIDATES_DIRNAME,
            checkpoints_dir=args.checkpoints_dir,
            resume=args.resume,
            hyperparameters=hyperparameters if model == "bert" else None,
            memory_limit_mb=args.memory_limit_mb,
        )
        print(retrain.comparison_table(outcome))
        outcomes.append(outcome)

    date = datetime.now().astimezone().isoformat(timespec="seconds")
    history.append_records(
        args.history,
        [
            retrain.history_record(
                outcome,
                dataset,
                date=date,
                dataset_hub_revision=dataset_hub_revision,
                baseline_revision=baseline.revision,
            )
            for outcome in outcomes
        ],
    )
    print(f"\nHistorique complété : {args.history}")
    print(f"Rien n'a été publié ; les nouveaux artefacts sont dans {args.work_dir / CANDIDATES_DIRNAME}")


if __name__ == "__main__":
    main()
