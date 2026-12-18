"""Le dataset de réentraînement sur le HF Hub : publication et téléchargement. Voir ADR-0016.

Le dataset préparé (`data/dataset/`, voir `tag_suggest/prepare.py`) vit dans un repo **dataset
privé** du Hub : il contient le fichier de l'enseignant, qu'on ne republie pas sans son accord. Le
repo se crée à la main, en privé, sur huggingface.co : ce code ne le crée jamais, et refuse de
publier dans un repo public ou introuvable. Son nom et la révision à utiliser sont épinglés dans
`models.lock.json` (`dataset_repo_id` et `dataset_revision`), à côté des poids (`hub.py`).

Deux révisions, deux rôles. La **révision du Hub** (sha de commit, épinglée dans `models.lock.json`)
dit quels fichiers télécharger. L'**empreinte** `sha256:` de `dataset.json` dit quelles données ils
contiennent : elle est notée dans le manifeste des artefacts entraînés dessus (`data_revision`) et
dans le message du commit publié. Après un téléchargement, les fichiers sont revérifiés contre
cette empreinte.

Le dossier est publié et téléchargé en entier, sans liste de fichiers : tout fichier ajouté au
dataset (par exemple le test récent) suit sans changement de ce code.

    tag-suggest-dataset publish [--source D] [--pin]   # envoie data/dataset/, affiche la révision
    tag-suggest-dataset download [--dest D]            # télécharge la révision épinglée

Ces commandes demandent un token du Hub (`HF_TOKEN` ou `hf auth login`), même pour télécharger :
le dataset est privé. Les poids, eux, se téléchargent toujours sans token.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import dataset_info, get_token, snapshot_download, upload_folder
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError

from tag_suggest import prepare
from tag_suggest.hub import PIN_FILE, DatasetPin, HubError, read_dataset_pin, write_dataset_pin
from tag_suggest.paths import DATASET_DIR

LOGIN_HINT = "définissez HF_TOKEN ou lancez `hf auth login`"


def _require_repo(pin: DatasetPin, pin_path: Path) -> str:
    if pin.repo_id is None:
        raise HubError(
            f"aucun dataset_repo_id dans {pin_path.name} : écrivez-y le nom du repo dataset privé "
            "(utilisateur/nom), créé à la main sur huggingface.co, voir README"
        )
    return pin.repo_id


def _require_token(action: str) -> str:
    token = get_token()
    if not token:
        raise HubError(f"{action} : aucun token du Hub, le dataset est privé : {LOGIN_HINT}")
    return token


def publish(directory: str | Path = DATASET_DIR, pin_path: str | Path = PIN_FILE, pin: bool = False) -> str:
    """Envoie le dossier du dataset dans le repo dataset privé ; renvoie la révision (commit) du Hub.

    Rien n'est envoyé si le dossier n'est pas un dataset préparé intact, si le repo est introuvable
    ou public, ou sans token. Le repo n'est jamais créé. Avec `pin`, la révision obtenue est écrite
    dans `dataset_revision` du fichier d'épinglage, sans toucher à celle des poids.
    """
    directory, pin_path = Path(directory), Path(pin_path)
    try:
        dataset = prepare.read_dataset(directory)
    except prepare.PrepareError as error:
        raise HubError(f"{directory} n'est pas un dataset valide, rien n'est publié : {error}") from None
    repo_id = _require_repo(read_dataset_pin(pin_path), pin_path)
    token = _require_token("publication impossible")

    try:
        visibility = dataset_info(repo_id, token=token).private
    except RepositoryNotFoundError:
        raise HubError(
            f"le dataset {repo_id} est introuvable (ou votre token n'y a pas accès). Créez-le à la main, "
            "en privé, sur https://huggingface.co/new-dataset : ce code ne crée jamais de repo."
        ) from None
    if visibility is not True:
        raise HubError(
            f"le dataset {repo_id} est public (ou sa visibilité est inconnue) : il contient le fichier "
            "de l'enseignant, qu'on ne republie pas sans son accord. Passez-le en privé (Settings > "
            "Change visibility) puis relancez. Rien n'a été publié."
        )

    commit = upload_folder(
        repo_id=repo_id,
        folder_path=directory,
        repo_type="dataset",
        token=token,
        commit_message=f"Publish the dataset ({dataset.revision})",
        ignore_patterns=["__pycache__/*", ".cache/*"],
        # Le commit reflète exactement le dossier : un fichier de données retiré en local l'est aussi
        # sur le Hub. La fiche du dataset (README.md), créée à la main, n'en fait pas partie.
        delete_patterns=["*.jsonl", prepare.MANIFEST_FILE],
    )
    revision = commit.oid
    if pin:
        write_dataset_pin(DatasetPin(repo_id=repo_id, revision=revision), pin_path)
    return revision


def download(dest: str | Path = DATASET_DIR, pin_path: str | Path = PIN_FILE) -> Path:
    """Télécharge le dataset à la révision épinglée dans `dest` et vérifie son empreinte.

    Les fichiers déjà présents dans `dest` sont remplacés. Un token est exigé : le repo est privé.
    """
    dest, pin_path = Path(dest), Path(pin_path)
    pin = read_dataset_pin(pin_path)
    repo_id = _require_repo(pin, pin_path)
    if pin.revision is None:
        raise HubError(
            f"aucune révision du dataset épinglée dans {pin_path.name} : publiez-le puis épinglez-le "
            "(tag-suggest-dataset publish --pin), voir README"
        )
    token = _require_token("téléchargement impossible")

    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=pin.revision,
            local_dir=dest,
            token=token,
        )
    except RevisionNotFoundError:
        raise HubError(
            f"la révision {pin.revision} du dataset {repo_id} est introuvable : vérifiez "
            f"dataset_revision dans {pin_path.name}"
        ) from None
    except RepositoryNotFoundError:
        raise HubError(
            f"le dataset {repo_id} est introuvable ou votre token n'y a pas accès (repo privé : il "
            "faut un token qui peut le lire)"
        ) from None

    try:
        prepare.read_dataset(dest)
    except prepare.PrepareError as error:
        raise HubError(f"le dataset téléchargé dans {dest} est invalide : {error}") from None
    return dest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tag-suggest-dataset", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    publish_parser = commands.add_parser("publish", help="envoie le dataset préparé sur le Hub (privé)")
    publish_parser.add_argument(
        "--source", type=Path, default=DATASET_DIR, help="dossier à envoyer (défaut : %(default)s)"
    )
    publish_parser.add_argument(
        "--pin", action="store_true", help=f"écrit la révision obtenue dans {PIN_FILE.name}"
    )

    download_parser = commands.add_parser("download", help="télécharge le dataset à la révision épinglée")
    download_parser.add_argument(
        "--dest", type=Path, default=DATASET_DIR, help="dossier cible (défaut : %(default)s)"
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "publish":
            revision = publish(args.source, pin=args.pin)
            print(f"Révision du Hub : {revision}")
            if args.pin:
                print(f"Épinglée dans {PIN_FILE.name} : à committer.")
            else:
                print(f"Pour l'épingler : relancez avec --pin, ou mettez-la dans {PIN_FILE.name}.")
        else:
            dest = download(args.dest)
            print(f"Dataset téléchargé et vérifié (empreinte de dataset.json) dans {dest}")
    except HubError as error:
        parser.exit(1, f"erreur : {error}\n")
    except HfHubHTTPError as error:
        parser.exit(
            1,
            f"erreur du Hub : {error}\nVérifiez votre token (HF_TOKEN ou hf auth login) et son droit "
            "d'accès au dataset.\n",
        )


if __name__ == "__main__":
    main()
