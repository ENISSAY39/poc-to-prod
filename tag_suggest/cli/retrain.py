"""Réentraîne le modèle classique, le compare au modèle publié et décide, sans rien publier.

    tag-suggest-retrain [--dataset DOSSIER | --download-dataset] [--work-dir D]
                        [--memory-limit-mb N] [--history FICHIER]

Seul le modèle classique (TF-IDF + régression logistique) est réentraîné : BERT n'est pas servi en
production (ADR-0014), le BERT publié reste tel qu'il est dans la révision épinglée, et sa reprise
d'entraînement est celle de `tag-suggest-train --model bert --resume` (ADR-0008).

La commande télécharge le modèle publié à la révision épinglée dans `models.lock.json` (sans token),
entraîne un nouveau modèle sur le dataset préparé (ADR-0016), les évalue tous deux sur les mêmes test sets
(historique et récent), affiche le tableau ancien contre nouveau, applique le seuil d'acceptation et ajoute
une ligne à l'historique des métriques.

Le dataset est un dossier local (défaut : data/dataset/, fait par `tag-suggest-prepare`) ; avec
`--download-dataset`, il est d'abord téléchargé du Hub à la révision épinglée (token requis). Le modèle
publié et le nouvel artefact vont dans le dossier de travail (défaut : data/retrain/), jamais dans
lab1/artifacts/.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from huggingface_hub.errors import HfHubHTTPError

from tag_suggest import acceptance, dataset_hub, history, hub, prepare, retrain
from tag_suggest.paths import DATASET_DIR, HISTORY_FILE, RETRAIN_DIR

# Ce que la commande explique par un message (« Erreur : ... »), sans trace d'appels.
EXPECTED_ERRORS = (retrain.RetrainError, hub.HubError, prepare.PrepareError, history.HistoryError)
PUBLISHED_DIRNAME = "published"  # <work-dir>/published/classic : le modèle publié téléchargé
CANDIDATES_DIRNAME = "candidates"  # <work-dir>/candidates/classic : le nouvel artefact


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tag-suggest-retrain", description=__doc__.split("\n\n")[0])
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
        help="modèle publié et nouvel artefact (défaut : %(default)s)",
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
        help="pic mémoire maximal du modèle, en Mo (défaut : %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        _run(args)
    except EXPECTED_ERRORS as error:
        raise SystemExit(f"Erreur : {error}") from None
    except HfHubHTTPError as error:
        raise SystemExit(
            f"Erreur du Hub : {error}\nVérifiez votre connexion et, pour le dataset, votre token (HF_TOKEN)."
        ) from None


def _run(args: argparse.Namespace) -> None:
    if args.download_dataset:
        dataset_hub.download(args.dataset, args.pin_file)
    dataset = prepare.read_dataset(args.dataset)
    print(
        f"dataset {dataset.revision} : {len(dataset.train)} posts d'entraînement, {len(dataset.val)} de "
        f"validation, test historique {len(dataset.test)}, test récent {len(dataset.recent)}"
    )
    if not len(dataset.recent):
        print("  pas de test récent : le modèle ne pourra pas être accepté (voir tag-suggest-collect)")

    # Le modèle publié d'abord : sans lui, rien à comparer, autant l'apprendre avant l'entraînement.
    baseline = hub.read_pin(args.pin_file)
    # Lu tôt, comme les poids : une erreur d'épinglage ne doit pas coûter un entraînement.
    dataset_hub_revision = hub.read_dataset_pin(args.pin_file).revision
    published_dir = args.work_dir / PUBLISHED_DIRNAME
    hub.download(published_dir, args.pin_file, models=[retrain.MODEL])  # le BERT publié n'est pas téléchargé
    print(f"modèle publié de la révision {baseline.revision} téléchargé dans {published_dir}")

    print(f"\n== {retrain.MODEL} ==")
    outcome = retrain.retrain_model(
        dataset,
        published_dir=published_dir,
        candidates_dir=args.work_dir / CANDIDATES_DIRNAME,
        memory_limit_mb=args.memory_limit_mb,
    )
    print(retrain.comparison_table(outcome))

    history.append_records(
        args.history,
        [
            retrain.history_record(
                outcome,
                dataset,
                date=datetime.now().astimezone().isoformat(timespec="seconds"),
                dataset_hub_revision=dataset_hub_revision,
                baseline_revision=baseline.revision,
            )
        ],
    )
    print(f"\nHistorique complété : {args.history}")
    print(f"Rien n'a été publié ; le nouvel artefact est dans {outcome.candidate_dir}")


if __name__ == "__main__":
    main()
