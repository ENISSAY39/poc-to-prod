"""Format d'artefact et chargeur commun. Voir docs/adr/0007-format-d-artefact-et-chargeur-commun.md.

Un artefact est un dossier qui contient un manifeste (`manifest.json`) et les fichiers du
modèle. `load_artifact` lit le manifeste et choisit le suggesteur d'après son type. Les
bibliothèques lourdes (torch, transformers) ne sont importées que pour le type qui en a
besoin. Le modèle public `bert` a deux types possibles : `bert` (torch, `save_pretrained`) et
`bert-onnx` (ONNX int8, servi sans torch).
"""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import MISSING, asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tag_suggest.models import Suggester

MANIFEST_FILE = "manifest.json"
FORMAT_VERSION = 1
MODEL_FILE_CLASSIC = "model.joblib"  # = classic.MODEL_FILE, sans importer classic


class ArtifactError(Exception):
    """Le dossier n'est pas un artefact exploitable (manifeste, version ou contenu incohérents)."""


@dataclass(frozen=True)
class Manifest:
    format_version: int
    type: str
    vocabulary: list[str]
    libraries: dict[str, str]
    trained_at: str
    git_commit: str | None
    # Révision du dataset d'entraînement (ADR-0016). Facultatif : les artefacts publiés avant
    # ce champ n'en ont pas et restent lisibles.
    data_revision: str | None = None


def installed_version(distribution: str) -> str:
    """Version installée d'une bibliothèque, sans l'importer."""
    from importlib.metadata import version

    return version(distribution)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def write_manifest(
    directory: str | Path,
    model_type: str,
    vocabulary: list[str],
    library_names: list[str],
    trained_at: str | None = None,
    git_commit: str | None = None,
    data_revision: str | None = None,
) -> Manifest:
    """Écrit `manifest.json` dans `directory`.

    Par défaut la date est maintenant et le commit est celui du repo courant ; les deux
    peuvent être imposés (réexport d'un artefact ancien). `data_revision` note le dataset
    d'entraînement, quand il en a une.
    """
    manifest = Manifest(
        format_version=FORMAT_VERSION,
        type=model_type,
        vocabulary=list(vocabulary),
        libraries={"python": platform.python_version()}
        | {name: installed_version(name) for name in library_names},
        trained_at=trained_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        git_commit=git_commit or _git_commit(),
        data_revision=data_revision,
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST_FILE).write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    return manifest


def read_manifest(directory: str | Path) -> Manifest:
    """Lit et valide `manifest.json` ; lève `ArtifactError` s'il manque, est invalide ou incomplet."""
    path = Path(directory) / MANIFEST_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ArtifactError(f"{path} est absent : {directory} n'est pas un artefact") from None
    except (OSError, ValueError) as error:
        raise ArtifactError(f"{path} est illisible ou n'est pas du JSON valide : {error}") from None
    if not isinstance(raw, dict):
        raise ArtifactError(f"{path} doit contenir un objet JSON")

    # La version du format d'abord : un format futur peut avoir d'autres champs.
    if "format_version" not in raw:
        raise ArtifactError(f"{path} : champ obligatoire absent : format_version")
    if raw["format_version"] != FORMAT_VERSION:
        raise ArtifactError(
            f"{path} : version de format {raw['format_version']!r} inconnue "
            f"(ce code lit la version {FORMAT_VERSION})"
        )
    required = [f.name for f in fields(Manifest) if f.default is MISSING]
    missing = [name for name in required if name not in raw]
    if missing:
        raise ArtifactError(f"{path} : champs obligatoires absents : {', '.join(missing)}")
    if not isinstance(raw["type"], str):
        raise ArtifactError(f"{path} : type doit être une chaîne (par exemple « classic » ou « bert »)")
    vocabulary = raw["vocabulary"]
    if not isinstance(vocabulary, list) or not all(isinstance(tag, str) for tag in vocabulary):
        raise ArtifactError(f"{path} : vocabulary doit être une liste de tags (chaînes)")
    if not isinstance(raw["libraries"], dict):
        raise ArtifactError(f"{path} : libraries doit être un objet JSON")
    if raw.get("data_revision") is not None and not isinstance(raw["data_revision"], str):
        raise ArtifactError(f"{path} : data_revision doit être une chaîne ou null")
    return Manifest(**{name: raw[name] for name in Manifest.__dataclass_fields__ if name in raw})


def _load_classic(directory: Path, manifest: Manifest) -> Suggester:
    import sklearn

    trained_with = manifest.libraries.get("scikit-learn")
    if trained_with is None:
        raise ArtifactError(f"{directory / MANIFEST_FILE} : la version de scikit-learn n'est pas notée")
    if _minor(trained_with) != _minor(sklearn.__version__):
        raise ArtifactError(
            f"{directory} a été entraîné avec scikit-learn {trained_with}, mais {sklearn.__version__} est "
            "installé : une autre version mineure peut donner des suggestions fausses. Installez "
            f"scikit-learn {_minor(trained_with)}.x ou réexportez l'artefact."
        )
    if not (directory / MODEL_FILE_CLASSIC).exists():
        raise ArtifactError(f"{directory / MODEL_FILE_CLASSIC} est absent")
    from tag_suggest.models.classic import ClassicSuggester

    return ClassicSuggester.load(directory, manifest.vocabulary)


def _load_bert(directory: Path, manifest: Manifest) -> Suggester:
    # Les labels se vérifient dans config.json, avant d'importer torch et de lire les poids.
    config_path = directory / "config.json"
    try:
        id2label = json.loads(config_path.read_text(encoding="utf-8")).get("id2label", {})
    except FileNotFoundError:
        raise ArtifactError(f"{config_path} est absent : {directory} n'est pas un artefact BERT") from None
    except (OSError, ValueError, AttributeError) as error:
        raise ArtifactError(f"{config_path} est illisible : {error}") from None
    labels = [id2label.get(str(i)) for i in range(len(manifest.vocabulary))]
    if len(id2label) != len(manifest.vocabulary) or labels != manifest.vocabulary:
        raise ArtifactError(
            f"{config_path} : config.id2label ne correspond pas au vocabulaire du manifeste "
            f"({len(id2label)} labels contre {len(manifest.vocabulary)} tags, ou ordre différent) : "
            "le modèle suggérerait de mauvais tags"
        )
    from tag_suggest.models.bert import BertSuggester

    return BertSuggester.load(directory, manifest.vocabulary)


def _load_bert_onnx(directory: Path, manifest: Manifest) -> Suggester:
    # Ni torch ni transformers ici. L'empreinte du vocabulaire est dans le fichier ONNX lui-même : c'est
    # donc `OnnxBertSuggester.load` qui vérifie tout, en n'ouvrant le modèle qu'une fois.
    from tag_suggest.models.onnx_bert import OnnxBertSuggester

    return OnnxBertSuggester.load(directory, manifest.vocabulary)


def _minor(version: str) -> str:
    """`1.9.1` -> `1.9`."""
    return ".".join(version.split(".")[:2])


# Type de modèle -> fonction de chargement. Chacune importe ses bibliothèques à l'appel.
LOADERS = {"classic": _load_classic, "bert": _load_bert, "bert-onnx": _load_bert_onnx}


def load_artifact(directory: str | Path) -> Suggester:
    """Charge l'artefact de `directory` et renvoie son suggesteur.

    Lève `ArtifactError`, avec un message explicite, si le dossier n'est pas un artefact
    exploitable avec les bibliothèques installées.
    """
    directory = Path(directory)
    manifest = read_manifest(directory)
    if manifest.type not in LOADERS:
        raise ArtifactError(
            f"{directory / MANIFEST_FILE} : type de modèle {manifest.type!r} inconnu "
            f"(attendu : {', '.join(LOADERS)})"
        )
    return LOADERS[manifest.type](directory, manifest)
