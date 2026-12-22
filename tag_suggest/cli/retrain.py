"""Réentraîne les deux modèles, les compare aux modèles publiés, et publie ceux qui sont acceptés.

    tag-suggest-retrain [--models classic bert] [--dataset DOSSIER | --download-dataset]
                        [--dataset-revision SHA] [--memory-limit-mb MODELE=N ...] [--summary FICHIER]
                        [--force | --no-publish] [--base BRANCHE] [--work-dir D] [--pin-file F]
                        [--history F] [--jobs N]

Les modèles : `classic` (TF-IDF et régression logistique) et `bert` (DistilBERT, servi en ONNX int8), ou un
seul avec `--models`. La commande télécharge les modèles publiés à la révision épinglée dans
`models.lock.json` (sans token), réentraîne chaque modèle sur le dataset préparé (ADR-0016), le compare à
**son** prédécesseur sur les mêmes test sets (historique et récent) et le juge seul. Un premier DistilBERT,
sans prédécesseur, est montré face au modèle classique ; vous le jugez au merge. Ensuite :

- au moins un modèle accepté (ou `--force`) : publie ses poids et la fiche sur le Hub en un seul commit
  (token requis), épingle la révision dans `models.lock.json`, note tous les résultats, refus compris, dans
  l'historique des métriques et dans `docs/historique-modeles.md`, committe ces trois fichiers seuls sur une
  nouvelle branche datée, la pousse et ouvre une PR avec `gh`. Le merge déploie. Les poids d'un modèle
  refusé ne sont jamais publiés ;
- tous refusés : un résultat normal (code de sortie 0), qui n'écrit ni ne publie rien ;
- `--no-publish` : un essai, qui entraîne et compare seulement (rien n'est publié, écrit, committé ni
  proposé : ni token, ni `gh`, ni dépôt propre n'y sont nécessaires).

Pour publier, la commande refuse de démarrer si les fichiers qu'elle committe ont des modifications non
committées, si la branche courante n'est pas celle visée par la PR (`--base`, défaut main), ou s'il manque
le token du Hub, une identité Git pour committer, ou un `gh` connecté qui voit le dépôt.

Le dataset est un dossier local (défaut : data/dataset/, fait par `tag-suggest-prepare`) ; avec
`--download-dataset`, il est d'abord téléchargé du Hub (token requis), à la révision épinglée ou à celle de
`--dataset-revision`. Cette option dit de quelle révision du Hub viennent les données : c'est vérifié avant
l'entraînement, puis la PR l'épingle avec les poids. Un dataset préparé avec l'ancien vocabulaire fixe
(avant l'ADR-0017) est refusé. Les modèles publiés, les nouveaux artefacts et les checkpoints vont dans le
dossier de travail (défaut : data/retrain/), jamais dans lab1/artifacts/ ni checkpoints/.

`--summary` ajoute à un fichier Markdown l'issue et les tableaux de l'exécution, même sans publication :
c'est prévu pour `$GITHUB_STEP_SUMMARY`.
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from tag_suggest import (
    acceptance,
    dataset_hub,
    gitflow,
    history,
    history_report,
    hub,
    model_card,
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
# Dans le dossier de travail, un sous-dossier par modèle.
PUBLISHED_DIRNAME = "published"  # les modèles publiés téléchargés
CANDIDATES_DIRNAME = "candidates"  # les nouveaux artefacts
CHECKPOINTS_DIRNAME = "checkpoints"  # ceux de BERT, effacés au réentraînement suivant


def _memory_limit(text: str) -> tuple[str, float]:
    model, _, number = text.partition("=")
    try:
        limit = float(number)
    except ValueError:
        limit = math.nan
    if model not in retrain.MODELS or not 0 < limit < math.inf:
        raise argparse.ArgumentTypeError(
            f"{text!r} n'est pas de la forme MODELE=N, avec MODELE parmi {', '.join(retrain.MODELS)} et N un "
            "nombre de Mo positif"
        )
    return model, limit


def _commit_sha(text: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", text.lower()):
        raise argparse.ArgumentTypeError(
            f"{text!r} n'est pas une révision du Hub : il faut le sha complet du commit (40 caractères "
            "hexadécimaux) ; une branche ou un tag désignerait un jour d'autres données"
        )
    return text.lower()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tag-suggest-retrain", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--models",
        nargs="+",
        choices=retrain.MODELS,
        default=retrain.MODELS,
        help="modèles à réentraîner (défaut : les deux)",
    )
    parser.add_argument(
        "--dataset", type=Path, default=DATASET_DIR, help="dossier du dataset préparé (défaut : %(default)s)"
    )
    parser.add_argument(
        "--download-dataset",
        action="store_true",
        help="télécharge d'abord le dataset du Hub dans --dataset, à la révision de --dataset-revision ou, "
        "sans elle, à celle qui est épinglée (token requis)",
    )
    parser.add_argument(
        "--dataset-revision",
        type=_commit_sha,
        metavar="SHA",
        help="révision du Hub d'où vient le dataset : vérifiée avant l'entraînement, épinglée dans la PR "
        "(défaut : l'épinglage du dataset ne change pas)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=RETRAIN_DIR,
        help="modèles publiés, nouveaux artefacts et checkpoints (défaut : %(default)s)",
    )
    parser.add_argument(
        "--pin-file",
        type=Path,
        default=hub.PIN_FILE,
        help="fichier d'épinglage des poids et du dataset (défaut : %(default)s)",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=HISTORY_FILE,
        help="historique des métriques, versionné (défaut : %(default)s)",
    )
    default_limits = ", ".join(f"{model}={limit:g}" for model, limit in acceptance.MEMORY_LIMITS_MB.items())
    parser.add_argument(
        "--memory-limit-mb",
        type=_memory_limit,
        action="append",
        default=[],
        metavar="MODELE=N",
        help=f"pic mémoire maximal d'un modèle, en Mo, répétable (défaut : {default_limits})",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        metavar="FICHIER",
        help="ajoute à ce fichier Markdown l'issue et les tableaux de l'exécution (pour GITHUB_STEP_SUMMARY)",
    )
    parser.add_argument(
        "--base",
        default="main",
        help="branche de départ, et visée par la PR : il faut être dessus (défaut : %(default)s)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        help="processus d'entraînement du modèle classique en parallèle (défaut : la moitié des cœurs, 6 au "
        "plus)",
    )
    what_to_publish = parser.add_mutually_exclusive_group()
    what_to_publish.add_argument(
        "--force",
        action="store_true",
        help="publie aussi les modèles refusés par le seuil ; l'historique le note (forced)",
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
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:  # le second : Hub injoignable
        raise SystemExit(
            f"Erreur du Hub : {error}\nVérifiez votre connexion et, pour le dataset, votre token (HF_TOKEN)."
        ) from None


def _run(args: argparse.Namespace) -> None:
    publishing = not args.no_publish
    # Avant tout, même avant de télécharger quoi que ce soit.
    checkout = _preflight(args) if publishing else None

    # Lus tôt : une erreur d'épinglage ne doit pas coûter un entraînement.
    baseline = hub.read_pin(args.pin_file)
    dataset, dataset_hub_revision = _load_dataset(args)

    # Le modèle classique publié sert toujours : prédécesseur du nouveau, ou référence d'un premier BERT.
    needed = [model for model in retrain.MODELS if model in args.models or model == retrain.REFERENCE]
    published_dir = args.work_dir / PUBLISHED_DIRNAME
    hub.download(published_dir, args.pin_file, models=needed)
    print(f"modèles publiés ({', '.join(needed)}) de la révision {baseline.revision} dans {published_dir}")

    outcomes = retrain.retrain_models(
        dataset,
        models=args.models,
        published_dir=published_dir,
        candidates_dir=args.work_dir / CANDIDATES_DIRNAME,
        checkpoints_dir=args.work_dir / CHECKPOINTS_DIRNAME,
        memory_limits_mb=dict(args.memory_limit_mb),
        force=args.force,
        n_jobs=args.jobs,
    )
    for outcome in outcomes:
        print(f"\n== {model_card.label(outcome.model)} ==\n{retrain.comparison_table(outcome)}")

    # Avant de publier : les tableaux doivent survivre à un échec de la publication.
    to_publish = [model_card.label(outcome.model) for outcome in outcomes if outcome.to_publish]
    if not publishing:
        issue = "Essai (--no-publish) : rien n'a été publié ni écrit."
    elif to_publish:
        issue = (
            f"À publier : {' et '.join(to_publish)}. L'adresse de la PR est à la fin, sauf en cas d'échec."
        )
    else:
        issue = "Aucun modèle accepté : rien n'a été publié, et il n'y a pas de PR."
    summary = f"## Réentraînement des modèles\n\n{issue}\n\n{retrain.summary_markdown(outcomes)}"
    _append_to_summary(args.summary, summary)

    if not publishing:
        print(f"\n{issue} Les nouveaux artefacts sont dans {args.work_dir / CANDIDATES_DIRNAME}")
        return
    if not to_publish:
        print(f"\n{issue} Aucun fichier du dépôt n'a changé ; --force publierait malgré le refus.")
        return

    now = datetime.now().astimezone()

    def record_of(outcome: retrain.ModelOutcome) -> dict:
        return retrain.history_record(
            outcome,
            dataset,
            date=now.isoformat(timespec="seconds"),
            dataset_hub_revision=dataset_hub_revision,
            baseline_revision=baseline.revision,
        )

    outcomes = release.publish(
        outcomes,
        record_of,
        pin_file=args.pin_file,
        history_file=args.history,
        dataset_revision=args.dataset_revision,
    )
    revision = next(outcome.published_revision for outcome in outcomes if outcome.to_publish)
    print(
        f"\nPublié sur le Hub : révision {revision}, épinglée dans {args.pin_file.name} ; "
        f"historique complété : {args.history}"
    )
    branch, url = release.propose(
        outcomes,
        [record_of(outcome) for outcome in outcomes],
        checkout,
        base=args.base,
        repo_id=baseline.repo_id,
        now=now,
        dataset_revision=args.dataset_revision,
    )
    print(f"Branche {branch} poussée (vous y êtes ; revenez sur {args.base} avec `git switch {args.base}`).")
    print(f"PR : {url}")
    _append_to_summary(args.summary, f"PR : {url}")


def _preflight(args: argparse.Namespace) -> gitflow.Checkout:
    """Ce qu'une publication demande, vérifié avant d'entraîner : token, dépôt propre, identité Git, `gh`."""
    hub.require_write_access(args.pin_file)
    files = [args.pin_file, args.history, history_report.report_path(args.history)]
    checkout = gitflow.require_clean(files, args.base)
    gitflow.require_identity(checkout.top)
    pullrequest.require_gh(checkout.top)
    return checkout


def _load_dataset(args: argparse.Namespace) -> tuple[prepare.PreparedDataset, str | None]:
    """Le dataset d'entraînement, téléchargé si on le demande, et la révision du Hub dont on sait qu'il vient.

    Elle n'est connue que si le dataset a été téléchargé, ou vérifié face à `--dataset-revision` ; sinon
    (`None`), il peut venir d'un autre `tag-suggest-prepare` que celui de la révision épinglée.
    """
    hub_revision = None
    if args.download_dataset:
        hub_revision = args.dataset_revision or hub.read_dataset_pin(args.pin_file).revision
        dataset_hub.download(args.dataset, args.pin_file, args.dataset_revision)
    dataset = prepare.read_dataset(args.dataset)
    if dataset.min_tag_examples is None:
        raise retrain.RetrainError(
            f"{args.dataset} a été préparé avec l'ancien vocabulaire fixe (avant l'ADR-0017) : relancez "
            "tag-suggest-prepare, puis tag-suggest-dataset publish"
        )
    print(
        f"dataset {dataset.revision} : {len(dataset.vocabulary)} tags, {len(dataset.train)} posts "
        f"d'entraînement, {len(dataset.val)} de validation, test historique {len(dataset.test)}, "
        f"test récent {len(dataset.recent)}"
    )
    if not len(dataset.recent):
        print("  pas de test récent : aucun modèle ne pourra être accepté (voir tag-suggest-collect)")

    if args.dataset_revision:
        if args.no_publish and not dataset_hub.get_token():  # un essai n'épingle rien : pas de token exigé
            print(f"  révision {args.dataset_revision} du dataset non vérifiée : aucun token du Hub")
        else:
            # Même après un téléchargement, qui sans réseau peut rendre l'ancien contenu du dossier.
            dataset_hub.require_published(dataset.revision, args.dataset_revision, args.pin_file)
            hub_revision = args.dataset_revision
    return dataset, hub_revision


def _append_to_summary(path: Path | None, text: str) -> None:
    """Ajoute `text` au résumé, s'il est demandé ; un échec est signalé mais n'arrête pas la commande."""
    if path is None:
        return
    try:
        with path.open("ab") as file:
            file.write(f"\n{text}\n".encode())
    except OSError as error:
        print(f"Attention : le résumé n'a pas pu être écrit dans {path} ({error})")


if __name__ == "__main__":
    main()
