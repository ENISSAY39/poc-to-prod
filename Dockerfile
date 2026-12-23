# syntax=docker/dockerfile:1
#
# Une seule image : Nginx (7860) devant FastAPI (/api) et Streamlit (/), supervisés par
# supervisord, le tout avec l'UID 1000 (ADR-0010, compatible Space Docker).
#
# Build nominal : les poids sont ceux de la révision épinglée dans models.lock.json (ADR-0003).
#     docker build -t tag-suggest .
# Build local (vérification locale uniquement, ne sert pas à déployer) : les poids viennent
# d'un dossier local d'artefacts, au lieu du Hub.
#     docker build -t tag-suggest:local --build-arg ARTIFACTS_SOURCE=local \
#         --build-context artifacts=lab1/artifacts .

ARG PYTHON_IMAGE=python:3.12-slim
ARG ARTIFACTS_SOURCE=hub

FROM ghcr.io/astral-sh/uv:0.11 AS uv


# --- Dépendances Python : ne change que si pyproject.toml ou uv.lock change -------------------
FROM ${PYTHON_IMAGE} AS venv
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project


# --- Poids : ne change que si models.lock.json change ------------------------------------------
# Étape indépendante de `venv` : une mise à jour de uv.lock ne doit pas retélécharger
# les poids. Le script ne dépend que de huggingface_hub, installé ici avec pip.
FROM ${PYTHON_IMAGE} AS weights-hub
RUN pip install --no-cache-dir "huggingface_hub>=2.4"
COPY models.lock.json docker/download_weights.py /tmp/weights/
RUN python /tmp/weights/download_weights.py /tmp/weights/models.lock.json /artifacts \
    && rm -rf /artifacts/.cache

# Variante réservée à la vérification locale : artefacts du contexte nommé « artifacts ».
FROM ${PYTHON_IMAGE} AS weights-local
COPY --from=artifacts / /artifacts/
RUN echo local > /artifacts/REVISION

FROM weights-${ARTIFACTS_SOURCE} AS weights


# --- Image finale ------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE}

RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv /opt/supervisor \
    && /opt/supervisor/bin/pip install --no-cache-dir supervisor==4.3.0 \
    && useradd --create-home --uid 1000 user \
    && mkdir -p /tmp/nginx && chown 1000:1000 /tmp/nginx

ENV HOME=/home/user \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TAG_SUGGEST_ARTIFACTS_DIR=/opt/artifacts \
    TAG_SUGGEST_API_URL=http://127.0.0.1:8000

# Fraction de CPU sur Render gratuit : moins de fils et d'arènes malloc (mesuré : quelques Mio, fils de l'API 62 -> 24).
ENV MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

# Les poids d'abord (peu changeants), puis l'environnement Python, puis le code.
COPY --from=weights /artifacts /opt/artifacts
COPY --from=venv /app/.venv /app/.venv
COPY pyproject.toml uv.lock README.md models.lock.json ./
COPY tag_suggest ./tag_suggest
# Installe le projet lui-même (commandes tag-suggest-*) ; les dépendances sont déjà là.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv \
    uv sync --frozen --no-dev

COPY docker/nginx.conf /etc/nginx/nginx.conf
COPY docker/supervisord.conf /etc/supervisord.conf
COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh

USER 1000
EXPOSE 7860
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
