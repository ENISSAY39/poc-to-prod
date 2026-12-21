"""Registre des modèles chargés, configuration et dépendances FastAPI.

Les tests remplacent `get_registry` (`app.dependency_overrides`) par un registre de faux
suggesteurs. Le chargement réel (`load_registry`) n'est lancé qu'au démarrage de l'application.
"""

import json
import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Request

from tag_suggest.api.schemas import TagScore
from tag_suggest.paths import ARTIFACTS_DIR

logger = logging.getLogger(__name__)

MODEL_NAMES = ("classic", "bert")
SERVED_MODELS_ENV = "TAG_SUGGEST_MODELS"
ARTIFACTS_DIR_ENV = "TAG_SUGGEST_ARTIFACTS_DIR"
REVISION_ENV = "TAG_SUGGEST_MODEL_REVISION"
DEFAULT_REVISION = "local"

# Batch (CSV de titres) : limites de taille et découpage interne en chunks.
BATCH_MAX_BYTES_ENV = "TAG_SUGGEST_BATCH_MAX_BYTES"
BATCH_MAX_ROWS_ENV = "TAG_SUGGEST_BATCH_MAX_ROWS"
CHUNK_SIZE_ENV = "TAG_SUGGEST_CHUNK_SIZE"
DEFAULT_BATCH_MAX_BYTES = 1_000_000  # 1 Mo
DEFAULT_BATCH_MAX_ROWS = 1_000
DEFAULT_CHUNK_SIZE = 64


def _positive_int_from_env(name: str, default: int) -> int:
    """Entier strictement positif de la variable d'environnement, sinon `default` (absente ou invalide)."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        logger.warning("%s=%r ignorée (entier strictement positif attendu), défaut %d", name, raw, default)
        return default
    return value


def batch_max_bytes_from_env() -> int:
    """Taille maximale d'un CSV de batch en octets : `TAG_SUGGEST_BATCH_MAX_BYTES`, sinon 1 Mo."""
    return _positive_int_from_env(BATCH_MAX_BYTES_ENV, DEFAULT_BATCH_MAX_BYTES)


def batch_max_rows_from_env() -> int:
    """Nombre maximal de lignes de données d'un batch : `TAG_SUGGEST_BATCH_MAX_ROWS`, sinon 1 000."""
    return _positive_int_from_env(BATCH_MAX_ROWS_ENV, DEFAULT_BATCH_MAX_ROWS)


def chunk_size_from_env() -> int:
    """Taille des chunks passés à `suggest()` : `TAG_SUGGEST_CHUNK_SIZE`, sinon 64."""
    return _positive_int_from_env(CHUNK_SIZE_ENV, DEFAULT_CHUNK_SIZE)


def served_models_from_env() -> tuple[str, ...]:
    """Modèles servis : `TAG_SUGGEST_MODELS` (noms séparés par des virgules), sinon les deux.

    Sur une machine de 512 Mo, `classic` seul évite de charger BERT, et torch si son artefact n'est
    pas en ONNX (ADR-0014). Un nom inconnu ou une liste vide est une erreur : le service refuse de
    démarrer plutôt que de charger, par défaut, plus de modèles que la machine n'en tient.
    """
    raw = os.environ.get(SERVED_MODELS_ENV)
    if raw is None:
        return MODEL_NAMES
    names = {name.strip() for name in raw.split(",") if name.strip()}
    unknown = names - set(MODEL_NAMES)
    if unknown or not names:
        raise ValueError(
            f"{SERVED_MODELS_ENV}={raw!r} : attendu un ou plusieurs noms parmi {', '.join(MODEL_NAMES)}"
        )
    return tuple(name for name in MODEL_NAMES if name in names)


def artifacts_dir_from_env() -> Path:
    """Dossier des artefacts : `TAG_SUGGEST_ARTIFACTS_DIR`, sinon `lab1/artifacts`."""
    return Path(os.environ.get(ARTIFACTS_DIR_ENV) or ARTIFACTS_DIR)


def revision_from_env() -> str:
    """Révision des poids servis : `TAG_SUGGEST_MODEL_REVISION`, sinon `local`.

    Point d'entrée pour l'épinglage de la révision du HF Hub (ticket #7).
    """
    return os.environ.get(REVISION_ENV) or DEFAULT_REVISION


@dataclass(frozen=True)
class LoadedModel:
    suggester: Any  # un Suggester : `vocabulary` et `suggest(titles, k)`
    revision: str
    metrics: dict[str, Any] = field(default_factory=dict)


class ModelUnavailable(Exception):
    """Le modèle demandé n'est pas chargé."""


class TurnLock:
    """Verrou qui sert les fils dans leur ordre d'arrivée.

    Un `threading.Lock` ne le garantit pas : le fil d'un gros batch, qui relâche puis reprend le verrou
    aussitôt, passerait presque toujours devant ceux qui attendent.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._next_ticket = 0
        self._serving = 0  # ticket du fil qui a le verrou, ou du prochain à l'avoir

    @property
    def waiting(self) -> int:
        """Nombre de fils qui attendent leur tour."""
        with self._condition:
            return max(self._next_ticket - self._serving - 1, 0)

    def __enter__(self) -> None:
        with self._condition:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._condition.wait_for(lambda: self._serving == ticket)

    def __exit__(self, *exception) -> None:
        with self._condition:
            self._serving += 1
            self._condition.notify_all()


class ModelRegistry:
    """Les modèles chargés, par nom, et ceux qui doivent l'être (`served`) pour que le service soit prêt."""

    def __init__(self, models: dict[str, LoadedModel] | None = None, served: Sequence[str] = MODEL_NAMES):
        self.models = dict(models or {})
        self.served = tuple(served)
        # Un seul verrou pour tous les modèles : les routes tournent dans un pool de fils, et deux
        # inférences simultanées, même sur deux modèles, additionneraient leurs pics de mémoire.
        self.inference_lock = TurnLock()

    @property
    def missing(self) -> list[str]:
        return [name for name in self.served if name not in self.models]

    @property
    def ready(self) -> bool:
        return not self.missing

    def get(self, name: str) -> LoadedModel:
        try:
            return self.models[name]
        except KeyError:
            raise ModelUnavailable(name) from None

    def suggest(
        self, name: str, titles: Sequence[str], k: int, min_score: float, chunk_size: int | None = None
    ) -> list[list[TagScore]]:
        """Une suggestion par titre : au plus k tags, par score décroissant, sans ceux sous le seuil.

        Les titres sont passés au suggesteur par chunks de `chunk_size` (tous d'un coup si None),
        pour borner la mémoire d'un gros batch. Une seule inférence à la fois dans le processus ; le
        verrou est rendu entre deux chunks, pour qu'un titre seul n'attende pas la fin d'un batch.
        """
        suggester = self.get(name).suggester
        size = chunk_size or max(len(titles), 1)
        suggestions = []
        for start in range(0, len(titles), size):
            with self.inference_lock:
                suggestions.extend(suggester.suggest(titles[start : start + size], k))
        return [
            [
                TagScore(tag=tag, score=score)
                for tag, score in sorted(s, key=lambda ts: -ts[1])[:k]
                if score >= min_score
            ]
            for s in suggestions
        ]


def read_metrics(directory: Path) -> dict[str, Any]:
    """Métriques de test de l'artefact (`metrics.json`), ou {} si le fichier n'existe pas."""
    path = directory / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_registry(
    artifacts_dir: Path, revision: str, model_names: Sequence[str] = MODEL_NAMES
) -> ModelRegistry:
    """Charge les artefacts `<artifacts_dir>/<model>/`. Un modèle qui échoue est journalisé et
    absent du registre : la route de santé répond alors 503."""
    from tag_suggest.models import load_artifact  # import paresseux : tire scikit-learn, onnxruntime, torch

    models = {}
    for name in model_names:
        directory = artifacts_dir / name
        try:
            suggester = load_artifact(directory)
        except Exception:
            logger.exception("Chargement du modèle %s impossible (%s)", name, directory)
            continue
        models[name] = LoadedModel(suggester, revision, read_metrics(directory))
        logger.info("Modèle %s chargé (révision %s)", name, revision)
    return ModelRegistry(models, served=model_names)


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry
