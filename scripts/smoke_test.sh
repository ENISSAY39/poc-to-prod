#!/usr/bin/env bash
# Test de fumée de l'image (ADR-0013) : lance un conteneur et vérifie, derrière Nginx, que
# l'API est saine, que l'interface Streamlit et la documentation sont servies, et qu'une
# suggestion simple répond. Code de sortie non nul au moindre échec, avec les logs du conteneur.
#
#   scripts/smoke_test.sh [IMAGE]       teste IMAGE (défaut : tag-suggest-smoke, construite ici)
#
# Sans argument, l'image est construite avec le build nominal (poids du Hub) ; pour la
# variante locale, construisez l'image vous-même (voir README) et passez son tag.
# Variables : PORT (défaut 7860, port de l'hôte), TIMEOUT (secondes, défaut 300).
set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE="${1:-}"
PORT="${PORT:-7860}"
TIMEOUT="${TIMEOUT:-300}"
BASE="http://127.0.0.1:${PORT}"
NAME="tag-suggest-smoke-$$"

if [ -z "$IMAGE" ]; then
    IMAGE="tag-suggest-smoke"
    echo "== Build de l'image ${IMAGE}"
    docker build -t "$IMAGE" .
fi

started=0
cleanup() {
    status=$?
    if [ "$status" -ne 0 ] && [ "$started" -eq 1 ]; then
        echo "== ÉCHEC (code ${status}) : logs du conteneur" >&2
        docker logs "$NAME" >&2 || true
    fi
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    exit "$status"
}
trap cleanup EXIT

fail() {
    echo "ÉCHEC : $*" >&2
    exit 1
}

echo "== Lancement du conteneur ${NAME} sur le port ${PORT}"
# /tmp vide, comme sur Render : le conteneur ne doit rien attendre de /tmp au démarrage.
docker run -d --name "$NAME" --tmpfs /tmp:uid=1000,gid=1000 -p "${PORT}:7860" "$IMAGE" >/dev/null
started=1

echo "== Attente de ${BASE}/api/health (au plus ${TIMEOUT} s)"
deadline=$((SECONDS + TIMEOUT))
until [ "$(curl -s -o /dev/null -w '%{http_code}' "${BASE}/api/health" || true)" = "200" ]; do
    if [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" != "true" ]; then
        fail "le conteneur s'est arrêté avant que /api/health réponde 200"
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
        fail "/api/health ne répond pas 200 après ${TIMEOUT} s"
    fi
    sleep 3
done
echo "   /api/health : 200"

echo "== / sert Streamlit"
page="$(curl -fsS "${BASE}/")" || fail "GET / a échoué"
echo "$page" | grep -qi "streamlit" || fail "GET / ne contient pas « streamlit »"
curl -fsS "${BASE}/_stcore/health" | grep -q "ok" || fail "/_stcore/health ne répond pas ok via Nginx"

echo "== /api/docs"
docs="$(curl -fsS "${BASE}/api/docs")" || fail "GET /api/docs a échoué"
echo "$docs" | grep -qi "swagger" || fail "/api/docs ne ressemble pas à la documentation OpenAPI"

echo "== POST /api/suggestions"
answer="$(curl -fsS -X POST "${BASE}/api/suggestions" \
    -H "Content-Type: application/json" \
    -d '{"title": "How to declare a variable in python", "model": "classic", "k": 3}')" \
    || fail "POST /api/suggestions a échoué"
echo "   $answer"
echo "$answer" | grep -q '"python"' || fail "la suggestion ne contient pas le tag python"

# Un modèle réentraîné sur le vocabulaire élargi (ADR-0017) doit suggérer les tags récents. Le modèle
# du lab, à 50 tags, ne connaît pas typescript : la vérification est alors sautée.
echo "== Vocabulaire élargi"
models="$(curl -fsS "${BASE}/api/models")" || fail "GET /api/models a échoué"
if grep -q '"typescript"' <<<"$models"; then
    answer="$(curl -fsS -X POST "${BASE}/api/suggestions" \
        -H "Content-Type: application/json" \
        -d '{"title": "How to declare a variable in TypeScript", "model": "classic", "k": 3}')" \
        || fail "POST /api/suggestions a échoué"
    echo "   $answer"
    grep -q '"typescript"' <<<"$answer" || fail "la suggestion ne contient pas le tag typescript"
else
    echo "   le modèle servi ne connaît pas typescript : non vérifié"
fi

# BERT n'est servi que si TAG_SUGGEST_MODELS le permet. Ses tags dépendent de la version publiée (torch
# ou ONNX, 50 tags ou vocabulaire élargi) : on vérifie seulement qu'il en suggère trois.
echo "== BERT"
if grep -q '"bert":' <<<"$models"; then
    answer="$(curl -fsS -X POST "${BASE}/api/suggestions" \
        -H "Content-Type: application/json" \
        -d '{"title": "How to declare a variable in python", "model": "bert", "k": 3}')" \
        || fail "POST /api/suggestions avec bert a échoué"
    echo "   $answer"
    tags="$(grep -o '"tag":' <<<"$answer" | wc -l || true)"
    [ "$tags" -eq 3 ] || fail "bert a suggéré ${tags} tags au lieu de 3"
else
    echo "   bert n'est pas servi : non vérifié"
fi

echo "== OK"
