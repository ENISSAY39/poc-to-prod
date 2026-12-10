"""Application FastAPI : suggestion pour un titre ou un batch CSV, santé et modèles.

Préfixe public `/api` : les routes sont montées sous `/api` dans l'application (routeur avec
`prefix="/api"`), et la documentation sert sur `/api/docs` et `/api/openapi.json`. Nginx transmet le
chemin intact (pas de `root_path`, pas de réécriture) : la même URL marche derrière le proxy et en
local avec `uvicorn` seul.

Lancement : `uv run tag-suggest-api` ou `uv run uvicorn tag_suggest.api.app:app`.
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Form, HTTPException, UploadFile

from tag_suggest.api.batch import BatchTooLarge, InvalidBatchFile, check_title, read_titles
from tag_suggest.api.deps import (
    ModelRegistry,
    ModelUnavailable,
    artifacts_dir_from_env,
    batch_max_bytes_from_env,
    batch_max_rows_from_env,
    chunk_size_from_env,
    get_registry,
    load_registry,
    revision_from_env,
    served_models_from_env,
)
from tag_suggest.api.schemas import (
    BatchResponse,
    BatchRow,
    HealthResponse,
    ModelInfo,
    ModelsResponse,
    SuggestionParams,
    SuggestionRequest,
    SuggestionResponse,
)

PREFIX = "/api"

Registry = Annotated[ModelRegistry, Depends(get_registry)]

router = APIRouter(prefix=PREFIX)


@router.post("/suggestions", response_model=SuggestionResponse, summary="Suggérer des tags pour un titre")
def suggest_for_title(request: SuggestionRequest, registry: Registry) -> SuggestionResponse:
    try:
        (tags,) = registry.suggest(request.model, [request.title], request.k, request.min_score)
        revision = registry.get(request.model).revision
    except ModelUnavailable:
        raise HTTPException(status_code=503, detail=f"Modèle non chargé : {request.model}") from None
    return SuggestionResponse(model=request.model, model_revision=revision, tags=tags)


@router.post("/suggestions/batch", response_model=BatchResponse, summary="Suggérer des tags pour un batch")
def suggest_for_batch(
    file: UploadFile, params: Annotated[SuggestionParams, Form()], registry: Registry
) -> BatchResponse:
    """Une suggestion par titre d'un CSV (colonne `title`, UTF-8, séparateur `,` ou `;`).

    `row` est le numéro de ligne de données : 1 = première ligne après l'en-tête. Un titre invalide
    (vide ou de plus de 150 caractères) est une erreur sur sa ligne, les autres sont traitées.
    """
    max_bytes = batch_max_bytes_from_env()
    content = file.file.read(max_bytes + 1)  # jamais plus que la limite + 1 octet en mémoire
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Fichier trop gros : {max_bytes} octets au maximum.")
    try:
        raw_titles = read_titles(content, batch_max_rows_from_env())
    except BatchTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from None
    except InvalidBatchFile as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    checked = [check_title(raw) for raw in raw_titles]
    valid = [title for title, error in checked if error is None]
    try:
        chunk_size = chunk_size_from_env()
        suggestions = iter(registry.suggest(params.model, valid, params.k, params.min_score, chunk_size))
        revision = registry.get(params.model).revision
    except ModelUnavailable:
        raise HTTPException(status_code=503, detail=f"Modèle non chargé : {params.model}") from None
    rows = [
        BatchRow(row=i, title=title, tags=[] if error else next(suggestions), error=error)
        for i, (title, error) in enumerate(checked, 1)
    ]
    return BatchResponse(model=params.model, model_revision=revision, rows=rows)


@router.get("/health", response_model=HealthResponse, summary="Santé : les modèles servis sont chargés")
def health(registry: Registry) -> HealthResponse:
    if not registry.ready:
        raise HTTPException(status_code=503, detail=f"Modèles non chargés : {', '.join(registry.missing)}")
    return HealthResponse(status="ok")


@router.get("/models", response_model=ModelsResponse, summary="Modèles disponibles")
def models(registry: Registry) -> ModelsResponse:
    return {
        name: ModelInfo(
            revision=model.revision, vocabulary=list(model.suggester.vocabulary), metrics=model.metrics
        )
        for name, model in registry.models.items()
    }


def create_app(load_models: bool = True) -> FastAPI:
    """Fabrique l'application. `load_models=False` ne charge rien au démarrage : les tests
    injectent un registre de faux suggesteurs avec `app.dependency_overrides[get_registry]`."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_models:
            app.state.registry = load_registry(
                artifacts_dir_from_env(), revision_from_env(), served_models_from_env()
            )
        yield

    app = FastAPI(
        title="Suggestion de tags Stack Overflow",
        description="Suggère les tags les plus probables pour le titre d'une question.",
        docs_url=f"{PREFIX}/docs",
        redoc_url=f"{PREFIX}/redoc",
        openapi_url=f"{PREFIX}/openapi.json",
        lifespan=lifespan,
    )
    app.state.registry = ModelRegistry()
    app.include_router(router)
    return app


# Instance servie par `uvicorn tag_suggest.api.app:app` : les modèles sont chargés au démarrage.
app = create_app()


def main() -> None:
    """Commande `tag-suggest-api` : lance uvicorn (HOST et PORT, 127.0.0.1:8000 par défaut)."""
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "tag_suggest.api.app:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )
