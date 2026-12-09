"""Schémas et types de validation de l'API.

Les types annotés (`Title`, `K`, `MinScore`, `ModelName`) portent les contraintes du contrat
(ADR-0011) en un seul endroit : la route d'un titre les utilise dans son corps JSON, et la route
de batch pourra les réutiliser pour ses champs de formulaire.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_TITLE_LENGTH = 150
MAX_K = 10

ModelName = Literal["classic", "bert"]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TITLE_LENGTH)]
K = Annotated[int, Field(ge=1, le=MAX_K)]
MinScore = Annotated[float, Field(ge=0, le=1)]


class SuggestionParams(BaseModel):
    """Paramètres communs à toute suggestion (titre unique ou batch)."""

    model: ModelName = "classic"
    k: K = 3
    min_score: MinScore = 0


class SuggestionRequest(SuggestionParams):
    title: Title


class TagScore(BaseModel):
    tag: str
    score: float


class SuggestionResponse(BaseModel):
    # `model_revision` commence par `model_` : on désactive l'espace de noms protégé de pydantic.
    model_config = ConfigDict(protected_namespaces=())

    model: ModelName
    model_revision: str
    tags: list[TagScore]


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ModelInfo(BaseModel):
    revision: str
    vocabulary: list[str]
    metrics: dict[str, Any]


ModelsResponse = dict[ModelName, ModelInfo]


class BatchRow(BaseModel):
    row: int  # numéro de ligne de données : 1 = première ligne après l'en-tête
    title: str
    tags: list[TagScore]
    error: str | None = None


class BatchResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model: ModelName
    model_revision: str
    rows: list[BatchRow]
