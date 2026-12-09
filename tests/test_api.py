"""Tests de l'API HTTP (ADR-0011, ADR-0013) avec de faux suggesteurs : ni poids ni torch."""

import pytest
from fakes import BERT_SCORES, CLASSIC_SCORES, make_registry
from fastapi.testclient import TestClient

from tag_suggest.api.app import create_app
from tag_suggest.api.deps import get_registry


def post(client, **body):
    body.setdefault("title", "How to declare a variable in python")
    return client.post("/api/suggestions", json=body)


# --- POST /api/suggestions : réponse ---------------------------------------------------------


def test_suggestion_uses_classic_and_k_3_by_default(client):
    response = post(client)

    assert response.status_code == 200
    assert response.json() == {
        "model": "classic",
        "model_revision": "rev-classic",
        "tags": [
            {"tag": "c#", "score": 0.9},
            {"tag": "python", "score": 0.6},
            {"tag": ".net", "score": 0.3},
        ],
    }


def test_tags_are_sorted_by_decreasing_score(client):
    scores = [tag["score"] for tag in post(client, k=5).json()["tags"]]

    assert scores == sorted(scores, reverse=True)
    assert len(scores) == 5


def test_bert_is_selectable_and_reports_its_own_revision(client):
    body = post(client, model="bert").json()

    assert body["model"] == "bert"
    assert body["model_revision"] == "rev-bert"
    assert [tag["tag"] for tag in body["tags"]] == ["python", "string", "c"]


def test_k_limits_the_number_of_tags(client):
    assert [tag["tag"] for tag in post(client, k=1).json()["tags"]] == ["c#"]


def test_k_larger_than_vocabulary_returns_what_exists(client):
    assert len(post(client, model="bert", k=10).json()["tags"]) == 3


def test_min_score_removes_tags_below_the_threshold(client):
    tags = post(client, k=5, min_score=0.3).json()["tags"]

    assert [tag["tag"] for tag in tags] == ["c#", "python", ".net"]


def test_min_score_equal_to_a_score_keeps_that_tag(client):
    tags = post(client, k=5, min_score=0.6).json()["tags"]

    assert [tag["tag"] for tag in tags] == ["c#", "python"]


def test_min_score_can_leave_no_tag(client):
    body = post(client, min_score=1).json()

    assert body["tags"] == []


@pytest.mark.parametrize("title", ["How to use c# generics", "c++ vs c# & rust", "a&b=c?d#e %20 +"])
def test_titles_with_special_characters_reach_the_model_intact(client, classic, title):
    response = post(client, title=title)

    assert response.status_code == 200
    assert classic.titles_seen == [title]


def test_title_is_stripped_before_reaching_the_model(client, classic):
    post(client, title="   padded title \n")

    assert classic.titles_seen == ["padded title"]


def test_title_of_exactly_150_characters_is_accepted(client):
    assert post(client, title="a" * 150).status_code == 200


# --- POST /api/suggestions : erreurs 422 -----------------------------------------------------


def assert_422_on(response, field):
    assert response.status_code == 422
    assert any(field in error["loc"] for error in response.json()["detail"])


@pytest.mark.parametrize("title", ["", "   ", "\t\n "])
def test_empty_or_blank_title_is_rejected(client, title):
    assert_422_on(post(client, title=title), "title")


def test_title_over_150_characters_is_rejected(client):
    assert_422_on(post(client, title="a" * 151), "title")


def test_title_is_required(client):
    assert_422_on(client.post("/api/suggestions", json={}), "title")


@pytest.mark.parametrize("k", [0, -1, 11])
def test_k_out_of_bounds_is_rejected(client, k):
    assert_422_on(post(client, k=k), "k")


@pytest.mark.parametrize("min_score", [-0.1, 1.1])
def test_min_score_out_of_bounds_is_rejected(client, min_score):
    assert_422_on(post(client, min_score=min_score), "min_score")


def test_unknown_model_is_rejected(client):
    assert_422_on(post(client, model="gpt"), "model")


# --- GET /api/health ---------------------------------------------------------------------------


def test_health_is_200_when_both_models_are_loaded(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_is_503_when_a_model_is_missing(classic):
    app = create_app(load_models=False)
    app.dependency_overrides[get_registry] = lambda: make_registry(classic=classic)
    response = TestClient(app).get("/api/health")

    assert response.status_code == 503
    assert "bert" in response.json()["detail"]


def test_health_is_503_before_any_model_is_loaded():
    app = create_app(load_models=False)

    assert TestClient(app).get("/api/health").status_code == 503


def test_suggestion_is_503_when_the_requested_model_is_not_loaded(classic):
    app = create_app(load_models=False)
    app.dependency_overrides[get_registry] = lambda: make_registry(classic=classic)

    assert post(TestClient(app), model="bert").status_code == 503


# --- GET /api/models ---------------------------------------------------------------------------


def test_models_lists_revision_vocabulary_and_metrics_of_each_model(client):
    response = client.get("/api/models")

    assert response.status_code == 200
    assert response.json() == {
        "classic": {
            "revision": "rev-classic",
            "vocabulary": sorted(CLASSIC_SCORES),
            "metrics": {"f1_micro": 0.45, "precision@3": 0.34},
        },
        "bert": {
            "revision": "rev-bert",
            "vocabulary": sorted(BERT_SCORES),
            "metrics": {"f1_micro": 0.44},
        },
    }


# --- Documentation OpenAPI sous le préfixe /api ------------------------------------------------


def test_docs_and_openapi_are_served_under_the_api_prefix(client):
    docs = client.get("/api/docs")
    schema = client.get("/api/openapi.json")

    assert docs.status_code == 200
    assert "/api/openapi.json" in docs.text
    assert schema.status_code == 200
    assert "/api/suggestions" in schema.json()["paths"]


def test_openapi_documents_only_the_public_api_paths(client):
    assert set(client.get("/api/openapi.json").json()["paths"]) == {
        "/api/suggestions",
        "/api/suggestions/batch",
        "/api/health",
        "/api/models",
    }


# --- Intégration : le vrai artefact classique --------------------------------------------------


@pytest.mark.integration
def test_real_classic_artifact_suggests_python_first():
    from tag_suggest.api.deps import artifacts_dir_from_env, load_registry

    # lab1/artifacts par défaut, ou TAG_SUGGEST_ARTIFACTS_DIR (la CI y télécharge le classique)
    registry = load_registry(artifacts_dir_from_env(), revision="local", model_names=("classic",))
    app = create_app(load_models=False)
    app.dependency_overrides[get_registry] = lambda: registry
    response = TestClient(app).post("/api/suggestions", json={"title": "How to declare a variable in python"})

    assert response.status_code == 200
    assert response.json()["tags"][0]["tag"] == "python"
