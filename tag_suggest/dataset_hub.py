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
dataset (par exemple le test récent) suit sans changement de ce code. « En entier » veut dire les
fichiers de la **racine** du repo : les sous-dossiers `state/` et `teacher/` (voir plus bas) ne sont
ni envoyés, ni effacés, ni téléchargés avec le dataset. Attention : dans les motifs du Hub, `*`
traverse les `/` (`*.jsonl` désigne aussi `state/pages.jsonl`), d'où les noms exacts des fichiers
du dataset pour les suppressions.

Le même repo garde ce qui manque à une machine neuve (un workflow programmé) pour reprendre la
collecte : l'**état**, hors du dataset préparé et à une révision à part (toujours la dernière, rien
n'est épinglé).

    state/pages.jsonl, state/state.json       cache de collecte (`data/stackexchange/`)
    state/recent_test_all_tags.jsonl          test récent figé (`data/recent_test_all_tags.jsonl`)
    teacher/stackoverflow_questions.csv       fichier de l'enseignant (`data-prof/`), facultatif

    tag-suggest-dataset publish [--source D] [--pin]   # envoie data/dataset/, affiche la révision
    tag-suggest-dataset download [--dest D]            # télécharge la révision épinglée
    tag-suggest-dataset publish-state [--cache-dir D] [--recent-test F] [--teacher-csv F] [--force]
    tag-suggest-dataset download-state [--cache-dir D] [--recent-test F] [--teacher-csv F] [--force]

`publish-state` envoie l'état en un seul commit ; un fichier facultatif absent en local (test récent,
fichier de l'enseignant) n'efface pas celui du Hub. Elle refuse, sans rien envoyer, de remplacer un
état du Hub qui contient ce que le local n'a pas (sens inverse de `download-state`) : `--force`.
`download-state` remet les fichiers aux chemins que lisent `tag-suggest-collect` et
`tag-suggest-prepare`, et refuse, sans rien écrire, d'écraser un
état local que le Hub n'a pas (requêtes en plus, autre test récent, autre fichier de l'enseignant) :
`--force` l'écrase. Le repère « collecté jusqu'à » de `state.json` (collecte incrémentale) fait partie de
ce que ces gardes comparent : un état plus avancé n'est jamais écrasé sans `--force`.

Ces commandes demandent un token du Hub (`HF_TOKEN` ou `hf auth login`), même pour télécharger :
le dataset est privé. Les poids, eux, se téléchargent toujours sans token.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import dataset_info, get_token, snapshot_download, upload_folder
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from tag_suggest import prepare, stackexchange
from tag_suggest.hub import PIN_FILE, DatasetPin, HubError, read_dataset_pin, write_dataset_pin
from tag_suggest.paths import DATASET_DIR, RECENT_TEST_FILE, STACKEXCHANGE_DIR, TEACHER_CSV

LOGIN_HINT = "définissez HF_TOKEN ou lancez `hf auth login`"

# Ce que le repo garde en dehors du dataset préparé : noms et dossiers dans le repo.
STATE_DIR = "state"
TEACHER_DIR = "teacher"
# Hors de la racine du repo : ni envoyé, ni téléchargé avec le dataset (`*` traverse les `/`).
SUBFOLDERS = "*/*"
PAGES_NAME = f"{STATE_DIR}/{stackexchange.PAGES_FILE}"
STATE_NAME = f"{STATE_DIR}/{stackexchange.STATE_FILE}"
RECENT_TEST_NAME = f"{STATE_DIR}/{RECENT_TEST_FILE.name}"
TEACHER_NAME = f"{TEACHER_DIR}/{TEACHER_CSV.name}"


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


def _require_private_repo(pin_path: Path) -> tuple[str, str]:
    """Le repo dataset et le token, après avoir vérifié que le repo existe et qu'il est privé."""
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
    return repo_id, token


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
    repo_id, token = _require_private_repo(pin_path)

    commit = upload_folder(
        repo_id=repo_id,
        folder_path=directory,
        repo_type="dataset",
        token=token,
        commit_message=f"Publish the dataset ({dataset.revision})",
        # Seuls les fichiers de la racine : un sous-dossier local (`state/`, `teacher/`, `.cache/`)
        # ne remplace rien sur le Hub. La fiche du repo (README.md), créée à la main, reste telle quelle.
        ignore_patterns=[SUBFOLDERS, "README.md", ".gitattributes"],
        # Le commit reflète le dossier : un fichier de données retiré en local l'est aussi sur le Hub.
        # Des noms exacts, jamais `*.jsonl` : il effacerait aussi `state/pages.jsonl`.
        delete_patterns=[*prepare.PART_FILES.values(), prepare.MANIFEST_FILE],
    )
    revision = commit.oid
    if pin:
        write_dataset_pin(DatasetPin(repo_id=repo_id, revision=revision), pin_path)
    return revision


def _fetch(repo_id: str, token: str, dest: str | Path, revision: str | None = None, **patterns) -> None:
    """Télécharge dans `dest` les fichiers du repo dataset choisis par `patterns`, à `revision` (défaut : la
    dernière). Les échecs prévisibles donnent une `HubError` qui dit quoi corriger."""
    try:
        snapshot_download(
            repo_id=repo_id, repo_type="dataset", revision=revision, local_dir=dest, token=token, **patterns
        )
    except RevisionNotFoundError:
        raise HubError(
            f"la révision {revision} du dataset {repo_id} est introuvable : vérifiez-la (par défaut, c'est "
            f"dataset_revision dans {PIN_FILE.name})"
        ) from None
    except RepositoryNotFoundError:
        raise HubError(
            f"le dataset {repo_id} est introuvable ou votre token n'y a pas accès (repo privé : il "
            "faut un token qui peut le lire)"
        ) from None
    except LocalEntryNotFoundError:
        raise HubError(f"le Hub est injoignable : {repo_id} n'a pas pu être téléchargé") from None


def download(
    dest: str | Path = DATASET_DIR, pin_path: str | Path = PIN_FILE, revision: str | None = None
) -> Path:
    """Télécharge le dataset à `revision` (défaut : la révision épinglée) dans `dest`, vérifie son empreinte.

    Les fichiers déjà présents dans `dest` sont remplacés. Un token est exigé : le repo est privé.
    """
    dest, pin_path = Path(dest), Path(pin_path)
    pin = read_dataset_pin(pin_path)
    repo_id = _require_repo(pin, pin_path)
    revision = revision or pin.revision
    if revision is None:
        raise HubError(
            f"aucune révision du dataset épinglée dans {pin_path.name} : publiez-le puis épinglez-le "
            "(tag-suggest-dataset publish --pin), voir README"
        )
    token = _require_token("téléchargement impossible")

    # Ni l'état de la collecte, ni le fichier de l'enseignant.
    _fetch(repo_id, token, dest, revision, ignore_patterns=[SUBFOLDERS])
    try:
        prepare.read_dataset(dest)
    except prepare.PrepareError as error:
        raise HubError(f"le dataset téléchargé dans {dest} est invalide : {error}") from None
    return dest


def require_published(fingerprint: str, revision: str, pin_path: str | Path = PIN_FILE) -> None:
    """Échoue si la révision `revision` du Hub ne contient pas le dataset d'empreinte `fingerprint`.

    À appeler avant d'épingler une révision avec un modèle : elle doit désigner ses données d'entraînement.
    L'empreinte (`sha256:`) est celle du `dataset.json` distant, seul fichier téléchargé. Un token est exigé.
    """
    pin_path = Path(pin_path)
    repo_id = _require_repo(read_dataset_pin(pin_path), pin_path)
    token = _require_token("vérification du dataset impossible")
    # Un dossier neuf : sans réseau, `snapshot_download` rend sans erreur un dossier déjà rempli.
    with tempfile.TemporaryDirectory(prefix="tag-suggest-dataset-") as temporary:
        _fetch(repo_id, token, temporary, revision, allow_patterns=[prepare.MANIFEST_FILE])
        try:
            manifest = json.loads((Path(temporary) / prepare.MANIFEST_FILE).read_text(encoding="utf-8"))
            published = manifest["revision"]
        except (OSError, ValueError, KeyError, TypeError):
            raise HubError(
                f"la révision {revision} du dataset {repo_id} ne contient pas de dataset préparé "
                f"({prepare.MANIFEST_FILE} absent ou illisible) : donnez celle qu'a affichée "
                "tag-suggest-dataset publish"
            ) from None
    if published != fingerprint:
        raise HubError(
            f"la révision {revision} du dataset {repo_id} contient d'autres données ({published}) que le "
            f"dataset d'entraînement ({fingerprint}) : publiez-le (tag-suggest-dataset publish) et donnez la "
            "révision obtenue, ou téléchargez celui de cette révision"
        )


# --- l'état de la collecte et le fichier de l'enseignant -----------------------------------------


@dataclass(frozen=True)
class StatePublication:
    revision: str  # le commit du Hub
    files: list[str]  # les fichiers envoyés, tels qu'ils sont nommés dans le repo


def _check_state(cache_dir: Path, recent_test: Path) -> None:
    """Le cache de collecte et le test récent (s'il existe) se relisent, sinon `HubError`."""
    for name in (stackexchange.PAGES_FILE, stackexchange.STATE_FILE):
        if not (cache_dir / name).is_file():
            raise HubError(
                f"{cache_dir / name} est introuvable : lancez tag-suggest-collect, rien n'est publié"
            )
    try:
        stackexchange.read_posts(cache_dir)
        state = json.loads((cache_dir / stackexchange.STATE_FILE).read_text(encoding="utf-8"))
        stackexchange.read_marker(cache_dir / stackexchange.STATE_FILE)  # instant de départ et repère
        state["backoff_until"]  # noqa: B018 : la clé doit être là
        if recent_test.exists():
            stackexchange.read_recent_test(recent_test)
    except (stackexchange.CollectError, OSError, ValueError, KeyError, TypeError) as error:
        raise HubError(f"l'état de la collecte est abîmé ({error}) : rien n'est publié") from None


def publish_state(
    cache_dir: str | Path = STACKEXCHANGE_DIR,
    recent_test: str | Path = RECENT_TEST_FILE,
    teacher_csv: str | Path | None = None,
    pin_path: str | Path = PIN_FILE,
    force: bool = False,
) -> StatePublication:
    """Envoie l'état de la collecte, le test récent figé et le fichier de l'enseignant, en un commit.

    Le cache (`pages.jsonl`, `state.json`) est exigé et relu avant l'envoi. Le test récent et le
    fichier de l'enseignant sont facultatifs : absents en local, ceux du Hub restent. `teacher_csv`
    vaut `None` pour le chemin par défaut (ignoré s'il est absent) ; donné et absent, c'est une
    erreur. Mêmes garde-fous que `publish` : repo existant et privé, token, jamais de création. Rien
    n'est supprimé sur le Hub et rien n'est épinglé : le dataset préparé n'est pas touché.

    Sans `force`, un état du Hub qui contient ce que le local n'a pas (lignes de `pages.jsonl` en
    plus, autre test récent, autre fichier de l'enseignant) fait refuser l'envoi : c'est le sens
    inverse de la garde de `download_state`. Un local en avance ou égal part sans question. Le repère
    « collecté jusqu'à » de `state.json` compte comme les requêtes : un état du Hub plus avancé n'est
    pas écrasé.
    """
    cache_dir, recent_test, pin_path = Path(cache_dir), Path(recent_test), Path(pin_path)
    if teacher_csv is not None and not Path(teacher_csv).is_file():
        raise HubError(f"{teacher_csv} est introuvable (fichier de l'enseignant demandé), rien n'est publié")
    teacher = Path(teacher_csv) if teacher_csv is not None else TEACHER_CSV
    _check_state(cache_dir, recent_test)
    repo_id, token = _require_private_repo(pin_path)

    sources = {
        PAGES_NAME: cache_dir / stackexchange.PAGES_FILE,
        STATE_NAME: cache_dir / stackexchange.STATE_FILE,
        RECENT_TEST_NAME: recent_test,
        TEACHER_NAME: teacher,
    }
    sources = {name: path for name, path in sources.items() if path.is_file()}
    if not force:
        behind = _names_the_hub_holds_more_of(repo_id, token, sources)
        if behind:
            raise HubError(
                "le Hub contient ce que l'état local n'a pas, rien n'est publié : "
                + ", ".join(behind)
                + ". Récupérez-le (download-state) ou écrasez-le avec --force."
            )
    # Un dossier qui ne s'efface pas (Windows) ne doit pas faire croire à l'échec d'un commit fait.
    with tempfile.TemporaryDirectory(prefix="tag-suggest-state-", ignore_cleanup_errors=True) as staging:
        for name, path in sources.items():  # un dossier qui décrit le commit
            target = Path(staging) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        commit = upload_folder(
            repo_id=repo_id,
            folder_path=staging,
            repo_type="dataset",
            token=token,
            commit_message="Publish the collection state"
            + (" and the teacher file" if teacher.is_file() else ""),
            # Pas de delete_patterns : un fichier absent d'ici (test récent, enseignant) reste sur le Hub.
        )
    return StatePublication(revision=commit.oid, files=list(sources))


def _complete_lines(path: Path) -> set[bytes]:
    return set(path.read_bytes().split(b"\n")[:-1]) if path.exists() else set()


def _holds_more(name: str, mine: Path, other: Path) -> bool:
    """Vrai si `mine` contient quelque chose qu'écraser `other` par `mine` ferait perdre."""
    if not mine.exists():
        return False
    if name == PAGES_NAME:
        # Le cache ne fait que grandir : seules les lignes terminées comptent (une écriture coupée se refait).
        return not _complete_lines(mine) <= _complete_lines(other)
    if name == STATE_NAME:
        # Le backoff ne compte pas. Le repère « collecté jusqu'à » si : écraser un état plus avancé ferait
        # refaire des pages (sans l'état plus avancé, ses requêtes n'ont pas forcément été faites ici).
        try:
            return stackexchange.read_marker(mine) > stackexchange.read_marker(other)
        except (OSError, ValueError, KeyError, TypeError):
            return False  # un état illisible n'est pas un état à protéger
    # Test récent figé, fichier de l'enseignant : deux versions différentes, on ne choisit pas.
    return other.exists() and mine.read_bytes() != other.read_bytes()


def _snapshot_state(repo_id: str, token: str, staging: str) -> dict[str, Path]:
    """Télécharge la dernière révision de `state/` et `teacher/` dans `staging` ; nom -> fichier reçu."""
    _fetch(repo_id, token, staging, allow_patterns=[f"{STATE_DIR}/*", f"{TEACHER_DIR}/*"])
    names = (PAGES_NAME, STATE_NAME, RECENT_TEST_NAME, TEACHER_NAME)
    return {name: Path(staging) / name for name in names if (Path(staging) / name).is_file()}


def _names_the_hub_holds_more_of(repo_id: str, token: str, sources: dict[str, Path]) -> list[str]:
    with tempfile.TemporaryDirectory(prefix="tag-suggest-state-") as staging:
        remote = _snapshot_state(repo_id, token, staging)
        absent = Path(staging) / "absent"
        return [name for name, path in remote.items() if _holds_more(name, path, sources.get(name, absent))]


def _write_atomically(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def download_state(
    cache_dir: str | Path = STACKEXCHANGE_DIR,
    recent_test: str | Path = RECENT_TEST_FILE,
    teacher_csv: str | Path = TEACHER_CSV,
    pin_path: str | Path = PIN_FILE,
    force: bool = False,
) -> list[Path]:
    """Remet l'état de la collecte, le test récent et le fichier de l'enseignant aux chemins donnés.

    Prend la **dernière** révision du repo, pas celle qui est épinglée (l'épinglage est celui du
    dataset préparé). Sans `force`, un état local que le Hub n'a pas (requêtes en plus, repère
    « collecté jusqu'à » plus avancé, autre test récent, autre fichier de l'enseignant) fait refuser
    tout le téléchargement : rien n'est écrit. Un
    fichier facultatif absent du Hub laisse le local tel quel. Renvoie les fichiers écrits.
    """
    cache_dir, recent_test, teacher_csv = Path(cache_dir), Path(recent_test), Path(teacher_csv)
    repo_id = _require_repo(read_dataset_pin(Path(pin_path)), Path(pin_path))
    token = _require_token("téléchargement impossible")
    targets = {
        PAGES_NAME: cache_dir / stackexchange.PAGES_FILE,
        STATE_NAME: cache_dir / stackexchange.STATE_FILE,
        RECENT_TEST_NAME: recent_test,
        TEACHER_NAME: teacher_csv,
    }

    with tempfile.TemporaryDirectory(prefix="tag-suggest-state-") as staging:
        remote = _snapshot_state(repo_id, token, staging)
        if not {PAGES_NAME, STATE_NAME} <= set(remote):
            raise HubError(
                f"le dataset {repo_id} ne contient pas encore l'état de la collecte : publiez-le d'abord "
                "depuis la machine qui l'a (tag-suggest-dataset publish-state)"
            )
        if not force:
            ahead = [targets[name] for name in remote if _holds_more(name, targets[name], remote[name])]
            if ahead:
                raise HubError(
                    "l'état local contient ce que le Hub n'a pas, rien n'est écrit : "
                    + ", ".join(str(path) for path in ahead)
                    + ". Publiez-le (publish-state) s'il est le bon, ou écrasez-le avec --force."
                )
        written = []
        for name, source in remote.items():
            _write_atomically(source, targets[name])
            written.append(targets[name])
    return written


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

    for name, helper in (("publish-state", "envoie"), ("download-state", "télécharge")):
        state_parser = commands.add_parser(
            name, help=f"{helper} l'état de la collecte, le test récent et le fichier de l'enseignant"
        )
        state_parser.add_argument(
            "--cache-dir", type=Path, default=STACKEXCHANGE_DIR, help="défaut : %(default)s"
        )
        state_parser.add_argument(
            "--recent-test", type=Path, default=RECENT_TEST_FILE, help="défaut : %(default)s"
        )
        if name == "publish-state":
            state_parser.add_argument(
                "--teacher-csv",
                type=Path,
                help=f"fichier de l'enseignant (défaut : {TEACHER_CSV}, ignoré s'il est absent)",
            )
            force_help = "envoie même si le Hub contient ce que le local n'a pas"
        else:
            state_parser.add_argument(
                "--teacher-csv", type=Path, default=TEACHER_CSV, help="défaut : %(default)s"
            )
            force_help = "écrase un état local que le Hub n'a pas"
        state_parser.add_argument("--force", action="store_true", help=force_help)

    args = parser.parse_args(argv)
    try:
        if args.command == "publish-state":
            publication = publish_state(args.cache_dir, args.recent_test, args.teacher_csv, force=args.force)
            print(f"Révision du Hub : {publication.revision}")
            print("Envoyé : " + ", ".join(publication.files))
            optional = {
                "test récent": RECENT_TEST_NAME,
                "fichier de l'enseignant": TEACHER_NAME,
            }
            missing = [label for label, name in optional.items() if name not in publication.files]
            if missing:
                print(f"Absent ici, celui du Hub est conservé : {', '.join(missing)}")
            print("Rien n'est épinglé : le dataset préparé n'a pas changé.")
        elif args.command == "download-state":
            written = download_state(args.cache_dir, args.recent_test, args.teacher_csv, force=args.force)
            print("État téléchargé (dernière révision du Hub) : " + ", ".join(str(path) for path in written))
        elif args.command == "publish":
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
