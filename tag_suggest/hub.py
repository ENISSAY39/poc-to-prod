"""Poids des modèles sur le HF Hub : publication et téléchargement. Voir ADR-0003.

Les artefacts (ADR-0007) vivent dans un repo modèle public du Hub, un dossier par modèle
(`classic/`, `bert/`). Le repo GitHub épingle la révision à déployer dans `models.lock.json`
(`repo_id` et `revision`) : un commit du code désigne toujours les mêmes poids. Le
téléchargement se fait à cette révision, sans token et sans Git LFS.

Le même fichier épingle aussi le dataset de réentraînement (ADR-0016), dans un repo dataset privé
(`dataset_repo_id` et `dataset_revision`, voir `tag_suggest/dataset_hub.py`). Les deux épinglages
sont indépendants : lire ou écrire les poids ne lit ni ne change les champs du dataset, et
inversement. Le fichier est toujours réécrit en entier d'un coup (fichier temporaire puis
remplacement), jamais à moitié.

    tag-suggest-publish --model classic [--pin]    # envoie l'artefact local, affiche la révision
    tag-suggest-download [--model M ...] [--dest D]  # télécharge la révision épinglée
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import auth_check, get_token, snapshot_download, upload_folder
from huggingface_hub.errors import HfHubHTTPError

from tag_suggest.models import MODEL_NAMES, ArtifactError, load_artifact
from tag_suggest.paths import ARTIFACTS_DIR, REPO_ROOT

PIN_FILE = REPO_ROOT / "models.lock.json"


class HubError(Exception):
    """Une opération sur le Hub ne peut pas être faite ; le message dit quoi corriger."""


@dataclass(frozen=True)
class Pin:
    repo_id: str
    revision: str | None


def read_pin(path: str | Path = PIN_FILE) -> Pin:
    """Lit le fichier d'épinglage. Une révision vide ou `null` donne `revision=None`."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        repo_id = raw["repo_id"]
        revision = raw.get("revision") or None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise HubError(
            f"{path} est illisible ou incomplet (attendu : repo_id et revision) : {error!r}"
        ) from None
    if not isinstance(repo_id, str) or not repo_id:
        raise HubError(f"{path} : repo_id doit être le nom du repo modèle (ex. utilisateur/nom)")
    return Pin(repo_id=repo_id, revision=revision)


@dataclass(frozen=True)
class DatasetPin:
    """Le dataset de réentraînement épinglé : `None` tant que rien n'est configuré ou publié."""

    repo_id: str | None
    revision: str | None


def read_dataset_pin(path: str | Path = PIN_FILE) -> DatasetPin:
    """Lit les champs du dataset (`dataset_repo_id`, `dataset_revision`), tous deux facultatifs.

    Une révision vide ou `null` donne `revision=None`. Les champs des poids ne servent pas ici.
    """
    path = Path(path)
    raw = _read_raw_pin(path)
    pin = {}
    for key in ("dataset_repo_id", "dataset_revision"):
        value = raw.get(key) or None
        if value is not None and not isinstance(value, str):
            raise HubError(f"{path} : {key} doit être une chaîne ou null, pas {value!r}")
        pin[key] = value
    return DatasetPin(repo_id=pin["dataset_repo_id"], revision=pin["dataset_revision"])


def write_pin(pin: Pin, path: str | Path = PIN_FILE) -> None:
    """Écrit `repo_id` et `revision` des poids, sans toucher aux autres champs du fichier."""
    _update_pin_file(Path(path), {"repo_id": pin.repo_id, "revision": pin.revision})


def write_dataset_pin(pin: DatasetPin, path: str | Path = PIN_FILE) -> None:
    """Écrit `dataset_repo_id` et `dataset_revision`, sans toucher aux autres champs du fichier."""
    _update_pin_file(Path(path), {"dataset_repo_id": pin.repo_id, "dataset_revision": pin.revision})


def _read_raw_pin(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("un objet JSON est attendu")
    except (OSError, ValueError) as error:
        raise HubError(f"{path} est illisible ou incomplet : {error!r}") from None
    return raw


def _update_pin_file(path: Path, updates: dict) -> None:
    """Fusionne `updates` dans le fichier d'épinglage et le remplace d'un coup.

    Les octets sont écrits tels quels (fin de ligne LF sur toutes les plateformes). Une erreur en
    route laisse l'ancien fichier intact.
    """
    raw = _read_raw_pin(path) if path.exists() else {}
    raw.update(updates)
    _replace_file(path, (json.dumps(raw, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def restore_pin(content: bytes, path: str | Path = PIN_FILE) -> None:
    """Remet le fichier d'épinglage à `content`, octet pour octet (un retour en arrière), d'un coup."""
    _replace_file(Path(path), content)


def _replace_file(path: Path, content: bytes) -> None:
    """Remplace `path` par `content` d'un coup : écrit à côté, puis renommé, donc jamais à moitié écrit."""
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        if path.exists():
            shutil.copymode(path, temporary)  # `mkstemp` crée le fichier en 0600
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def pinned_revision(path: str | Path = PIN_FILE) -> str | None:
    """La révision épinglée (sha de commit du repo modèle), ou `None` si rien n'est épinglé."""
    return read_pin(path).revision


def download(
    dest: str | Path = ARTIFACTS_DIR,
    pin_path: str | Path = PIN_FILE,
    models: Sequence[str] = MODEL_NAMES,
) -> Path:
    """Télécharge les artefacts de `models` (les deux par défaut) à la révision épinglée dans `dest`.

    Aucun token n'est exigé (repo public) et le CSV du lab n'est pas nécessaire.
    """
    pin = read_pin(pin_path)
    if pin.revision is None:
        raise HubError(
            f"aucune révision épinglée dans {pin_path} : publiez les poids puis épinglez-les "
            "(tag-suggest-publish --model ... --pin), voir README"
        )
    dest = Path(dest)
    snapshot_download(
        repo_id=pin.repo_id,
        revision=pin.revision,
        allow_patterns=[f"{name}/*" for name in models],
        local_dir=dest,
    )
    return dest


def publish(
    model: str, artifacts_dir: str | Path = ARTIFACTS_DIR, pin_path: str | Path = PIN_FILE, pin: bool = False
) -> str:
    """Envoie l'artefact local de `model` dans son dossier du repo modèle ; renvoie la révision.

    L'artefact est d'abord ouvert avec le chargeur commun : un artefact invalide n'est pas
    publié. Le dossier du modèle est remplacé en entier : sans cela, un BERT en ONNX publié par-dessus
    l'ancien garderait `model.safetensors` (438 Mo) dans le repo et dans l'image. Le token est celui de
    l'utilisateur (`HF_TOKEN` ou `hf auth login`). Avec `pin`, la révision obtenue est écrite dans le
    fichier d'épinglage.
    """
    directory = Path(artifacts_dir) / model
    if not directory.is_dir():
        raise HubError(f"{directory} n'existe pas : lancez d'abord tag-suggest-train --model {model}")
    try:
        load_artifact(directory)
    except ArtifactError as error:
        raise HubError(f"{directory} n'est pas un artefact valide, rien n'est publié : {error}") from None

    target = read_pin(pin_path)
    commit = upload_folder(
        repo_id=target.repo_id,
        folder_path=directory,
        path_in_repo=model,
        repo_type="model",
        commit_message=f"Publish the {model} artifact",
        ignore_patterns=["__pycache__/*", ".cache/*"],
        delete_patterns=["*"],  # relatif à `path_in_repo` : seul le dossier de ce modèle est vidé
    )
    revision = commit.oid
    if pin:
        write_pin(Pin(repo_id=target.repo_id, revision=revision), pin_path)  # ne touche que les poids
    return revision


def require_token() -> None:
    """Échoue tout de suite sans token du Hub : mieux vaut le savoir avant d'entraîner."""
    if not get_token():
        raise HubError(
            "aucun token du Hub : la publication des poids en demande un (écriture sur le repo des poids). "
            "Définissez HF_TOKEN ou lancez `hf auth login`, ou ajoutez --no-publish pour un essai"
        )


def require_write_access(pin_path: str | Path = PIN_FILE) -> None:
    """Échoue tout de suite si le token ne peut pas écrire dans le repo des poids : un token en lecture
    seule, expiré ou d'un autre compte ne doit pas se découvrir après des heures d'entraînement."""
    require_token()
    repo_id = read_pin(pin_path).repo_id
    try:
        auth_check(repo_id, repo_type="model", write=True)
    except HfHubHTTPError as error:
        status = getattr(error.response, "status_code", "?")
        raise HubError(
            f"le token du Hub ne peut pas écrire dans {repo_id} (réponse {status}) : donnez dans HF_TOKEN, "
            "ou par `hf auth login`, un token qui a le droit d'écriture sur ce repo, ou ajoutez --no-publish "
            "pour un essai"
        ) from None
    except Exception as error:  # le réseau : sans réponse, on ne part pas
        raise HubError(
            f"le droit d'écrire dans {repo_id} n'a pas pu être vérifié ({error}) : vérifiez la connexion au "
            "Hub, ou ajoutez --no-publish pour un essai"
        ) from None


def publish_models(
    artifacts: Mapping[str, str | Path],
    *,
    card: str | None = None,
    pin_path: str | Path = PIN_FILE,
) -> str:
    """Envoie les artefacts de `artifacts` (modèle -> dossier) et la fiche du repo en **un seul commit**.

    La révision obtenue vaut « révision épinglée + modèles donnés », quoi qu'il y ait sur la tête du repo :
    les dossiers des modèles donnés sont remplacés en entier, et celui de chaque autre modèle de
    `MODEL_NAMES` est remis tel qu'il est à la révision épinglée (absent s'il n'y est pas). Sans cela, un
    modèle publié pour une PR fermée sans merge resterait sur la tête du repo et reviendrait avec la
    publication suivante. Sans révision épinglée, les autres modèles restent ceux de la tête du repo.

    `card` est le texte du `README.md` du repo. Chaque artefact donné est d'abord ouvert avec le chargeur
    commun : un artefact invalide n'est pas publié. Un modèle remis tel quel n'est pas rouvert, et le Hub
    ne reçoit pas de nouveau ses fichiers inchangés. Tout est téléchargé avant le commit : un échec ne
    laisse aucun effet. Le token est celui de l'utilisateur (`HF_TOKEN` ou `hf auth login`). Ne change pas
    le fichier d'épinglage : c'est à l'appelant d'épingler la révision renvoyée.
    """
    for directory in artifacts.values():
        try:
            load_artifact(Path(directory))
        except ArtifactError as error:
            raise HubError(f"{directory} n'est pas un artefact valide, rien n'est publié : {error}") from None

    target = read_pin(pin_path)
    kept = [] if target.revision is None else [model for model in MODEL_NAMES if model not in artifacts]
    # Le commit est décrit par un dossier : un sous-dossier par modèle, et la fiche à la racine.
    # Un dossier qui ne s'efface pas (Windows) ne doit pas faire croire à l'échec d'un commit fait.
    with tempfile.TemporaryDirectory(prefix="tag-suggest-publish-", ignore_cleanup_errors=True) as temporary:
        stage, pinned = Path(temporary) / "stage", Path(temporary) / "pinned"
        stage.mkdir()
        if kept:
            # Dans un dossier neuf : si le Hub ne répond pas, `snapshot_download` rend un dossier déjà
            # rempli sans lever d'erreur, et le modèle manquant serait supprimé par le commit.
            download(pinned, pin_path, kept)
        for model in kept:
            if (pinned / model).is_dir():
                shutil.move(pinned / model, stage / model)
        for model, directory in artifacts.items():
            shutil.copytree(directory, stage / model, ignore=shutil.ignore_patterns("__pycache__", ".cache"))
        if card is not None:
            (stage / "README.md").write_bytes(card.encode("utf-8"))
        commit = upload_folder(
            repo_id=target.repo_id,
            folder_path=stage,
            repo_type="model",
            commit_message=f"Publish the {' and '.join(artifacts)} artifact"
            + (" and the model card" if card else ""),
            # Relatifs à la racine du repo : ces dossiers n'auront que les fichiers de `stage`.
            delete_patterns=[f"{model}/*" for model in (*artifacts, *kept)],
        )
    return commit.oid


def _run(parser: argparse.ArgumentParser, action):
    try:
        return action()
    except HubError as error:
        parser.exit(1, f"erreur : {error}\n")
    except HfHubHTTPError as error:
        parser.exit(
            1,
            f"erreur du Hub : {error}\nVérifiez que le repo existe et, pour publier, que vous êtes "
            "connecté (HF_TOKEN ou hf auth login) avec un droit d'écriture.\n",
        )


def publish_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tag-suggest-publish", description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--pin", action="store_true", help=f"écrit la révision obtenue dans {PIN_FILE.name}")
    args = parser.parse_args(argv)

    revision = _run(parser, lambda: publish(args.model, pin=args.pin))
    print(f"Révision : {revision}")
    if args.pin:
        print(f"Épinglée dans {PIN_FILE.name} : à committer.")
    else:
        print(f"Pour l'épingler : relancez avec --pin, ou mettez-la dans {PIN_FILE.name}.")


def download_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tag-suggest-download", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--model",
        action="append",
        choices=MODEL_NAMES,
        help="modèle à télécharger, répétable (défaut : les deux)",
    )
    parser.add_argument(
        "--dest", type=Path, default=ARTIFACTS_DIR, help="dossier cible (défaut : lab1/artifacts)"
    )
    args = parser.parse_args(argv)

    dest = _run(parser, lambda: download(args.dest, models=args.model or MODEL_NAMES))
    print(f"Artefacts de la révision {pinned_revision()} téléchargés dans {dest}", file=sys.stderr)
