"""Réentraîne le modèle classique, le compare au modèle publié, décide, et publie ce qui est accepté.

    tag-suggest-retrain [--dataset DOSSIER | --download-dataset] [--work-dir D] [--memory-limit-mb N]
                        [--force | --no-publish] [--base BRANCHE] [--pin-file F] [--history F] [--jobs N]

Seul le modèle classique (TF-IDF + régression logistique) est réentraîné : BERT n'est pas servi en
production (ADR-0014), le BERT publié reste tel qu'il est dans la révision épinglée, et sa reprise
d'entraînement est celle de `tag-suggest-train --model bert --resume` (ADR-0008).

La commande télécharge le modèle publié à la révision épinglée dans `models.lock.json` (sans token),
entraîne un nouveau modèle sur le dataset préparé (ADR-0016), les évalue tous deux sur les mêmes test sets
(historique et récent), affiche le tableau ancien contre nouveau et applique le seuil d'acceptation.

Le nouveau modèle connaît le vocabulaire du dataset, tiré des données (ADR-0017), et non celui du modèle
publié : les deux sont jugés sur les mêmes posts et les mêmes bonnes réponses (les tags de ces posts dans
le nouveau vocabulaire), et, à titre informatif, sur les seuls tags du modèle publié. Un dataset préparé
avec l'ancien vocabulaire fixe est refusé. Puis :

- modèle accepté (ou `--force`) : publie les poids et la fiche du modèle sur le Hub (token requis), épingle
  la révision dans `models.lock.json`, complète l'historique des métriques, regénère
  `docs/historique-modeles.md`, committe ces trois fichiers seuls sur une nouvelle branche datée, la
  pousse et ouvre une PR avec `gh`. Le merge déploie ;
- modèle refusé : rien n'est publié ; la ligne de refus reste dans l'historique local, avec
  `docs/historique-modeles.md` regénéré, à committer quand vous voulez ;
- `--no-publish` : un essai, qui entraîne et compare seulement (rien n'est publié, écrit, committé ni
  proposé : ni token, ni `gh`, ni dépôt propre n'y sont nécessaires).

La commande refuse de démarrer, avant tout entraînement, si `models.lock.json`, l'historique ou
`docs/historique-modeles.md` ont des modifications non committées, si vous n'êtes pas sur la branche
visée par la PR (`--base`, défaut main), ou s'il manque le token du Hub ou `gh`.

Le dataset est un dossier local (défaut : data/dataset/, fait par `tag-suggest-prepare`) ; avec
`--download-dataset`, il est d'abord téléchargé du Hub à la révision épinglée (token requis). Le modèle
publié et le nouvel artefact vont dans le dossier de travail (défaut : data/retrain/), jamais dans
lab1/artifacts/.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from huggingface_hub.errors import HfHubHTTPError

from tag_suggest import (
    acceptance,
    dataset_hub,
    gitflow,
    history,
    history_report,
    hub,
    prepare,
    pullrequest,
    release,
    retrain,
)
from tag_suggest.paths import DATASET_DIR, HISTORY_FILE, RETRAIN_DIR

# Ce que la commande explique par un message (« Erreur : ... »), sans trace d'appels.
EXPECTED_ERRORS = (
    retrain.RetrainError,
    hub.HubError,
    prepare.PrepareError,
    history.HistoryError,
    gitflow.GitError,
    pullrequest.PullRequestError,
)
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
    parser.add_argument(
        "--base",
        default="main",
        help="branche de départ, et visée par la PR : il faut être dessus (défaut : %(default)s)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        help="processus d'entraînement en parallèle (défaut : la moitié des cœurs, 6 au plus)",
    )
    what_to_publish = parser.add_mutually_exclusive_group()
    what_to_publish.add_argument(
        "--force",
        action="store_true",
        help="publie le modèle même s'il est refusé par le seuil ; l'historique le note (forced)",
    )
    what_to_publish.add_argument(
        "--no-publish",
        action="store_true",
        help="essai : entraîne et compare seulement, sans rien publier, écrire, committer ni proposer",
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
    publishing = not args.no_publish
    checkout = (
        _preflight(args) if publishing else None
    )  # avant tout, même avant de télécharger quoi que ce soit

    if args.download_dataset:
        dataset_hub.download(args.dataset, args.pin_file)
    dataset = prepare.read_dataset(args.dataset)
    if dataset.min_tag_examples is None:
        raise retrain.RetrainError(
            f"{args.dataset} a été préparé avec l'ancien vocabulaire fixe (avant l'ADR-0017) : relancez "
            "tag-suggest-prepare, puis tag-suggest-dataset publish --pin"
        )
    print(
        f"dataset {dataset.revision} : {len(dataset.vocabulary)} tags, {len(dataset.train)} posts "
        f"d'entraînement, {len(dataset.val)} de validation, test historique {len(dataset.test)}, "
        f"test récent {len(dataset.recent)}"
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
        n_jobs=args.jobs,
    )
    outcome = replace(
        outcome, forced=args.force and not outcome.decision.accepted
    )  # noté seulement s'il sert
    print(retrain.comparison_table(outcome))

    if not publishing:
        print(
            "\nEssai (--no-publish) : rien n'a été publié ni écrit ; "
            f"le nouvel artefact est dans {outcome.candidate_dir}"
        )
        return

    now = datetime.now().astimezone()

    def record_of(result: retrain.ModelOutcome) -> dict:
        return retrain.history_record(
            result,
            dataset,
            date=now.isoformat(timespec="seconds"),
            dataset_hub_revision=dataset_hub_revision,
            baseline_revision=baseline.revision,
        )

    if not (outcome.decision.accepted or outcome.forced):
        history.append_records(args.history, [record_of(outcome)])
        report = history_report.write(args.history)
        print(
            f"\nRefusé : rien n'a été publié, {args.pin_file.name} n'a pas bougé. La ligne de refus est dans "
            f"{args.history} et {report} est à jour : committez les deux quand vous voulez (la commande ne "
            "démarre pas tant qu'ils ont des modifications non committées). --force publierait ce modèle "
            "malgré le refus."
        )
        return

    outcome = release.publish(outcome, record_of, pin_file=args.pin_file, history_file=args.history)
    print(
        f"\nPublié sur le Hub : révision {outcome.published_revision}, épinglée dans {args.pin_file.name} ; "
        f"historique complété : {args.history}"
    )
    branch, url = release.propose(
        outcome, record_of(outcome), checkout, base=args.base, repo_id=baseline.repo_id, now=now
    )
    print(f"Branche {branch} poussée (vous y êtes ; revenez sur {args.base} avec `git switch {args.base}`).")
    print(f"PR : {url}")


def _preflight(args: argparse.Namespace) -> gitflow.Checkout:
    """Ce qu'une publication demande, vérifié avant d'entraîner : token, `gh`, dépôt Git propre."""
    hub.require_token()
    files = [args.pin_file, args.history, history_report.report_path(args.history)]
    checkout = gitflow.require_clean(files, args.base)
    pullrequest.require_gh(checkout.top)
    return checkout


if __name__ == "__main__":
    main()
