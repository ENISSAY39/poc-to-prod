"""Tests du client HTTP de l'interface et de la fusion des résultats du batch.

Seams : `TagSuggestClient` (contre une API simulée par `httpx.MockTransport`, sans réseau)
et les fonctions pures de `tag_suggest.ui.results`.
"""

import json

import httpx
import pytest

from tag_suggest.ui.client import ApiError, TagSuggestClient
from tag_suggest.ui.results import merge_batch_results, metrics_caption, metrics_table


def make_client(handler) -> TagSuggestClient:
    return TagSuggestClient("http://api.test", transport=httpx.MockTransport(handler))


def test_suggest_posts_json_and_returns_the_suggestion():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"model": "classic", "model_revision": "abc", "tags": [{"tag": "c#", "score": 0.9}]},
        )

    result = make_client(handler).suggest("How to use c# & c++?", model="bert", k=5, min_score=0.1)

    assert seen["method"] == "POST"
    assert seen["url"] == "http://api.test/api/suggestions"
    assert seen["body"] == {"title": "How to use c# & c++?", "model": "bert", "k": 5, "min_score": 0.1}
    assert result["tags"] == [{"tag": "c#", "score": 0.9}]


def test_422_validation_detail_is_made_readable():
    def handler(request: httpx.Request) -> httpx.Response:
        detail = [
            {"loc": ["body", "title"], "msg": "String should have at most 150 characters", "type": "x"},
            {"loc": ["body", "k"], "msg": "Input should be less than or equal to 10", "type": "y"},
        ]
        return httpx.Response(422, json={"detail": detail})

    with pytest.raises(ApiError) as error:
        make_client(handler).suggest("x")

    assert error.value.status_code == 422
    assert "title : String should have at most 150 characters" in str(error.value)
    assert "k : Input should be less than or equal to 10" in str(error.value)
    assert "body" not in str(error.value)


def test_422_with_a_string_detail_is_shown_as_is():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "Colonne 'title' absente"})

    with pytest.raises(ApiError) as error:
        make_client(handler).suggest("x")

    assert "Colonne 'title' absente" in str(error.value)


def test_413_explains_that_the_file_is_too_large():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(413, json={"detail": "Plus de 1000 lignes"})

    with pytest.raises(ApiError) as error:
        make_client(handler).suggest("x")

    assert error.value.status_code == 413
    assert "trop volumineux" in str(error.value)
    assert "Plus de 1000 lignes" in str(error.value)


def test_unreachable_api_gives_a_clear_message():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError) as error:
        make_client(handler).suggest("x")

    assert error.value.status_code is None
    assert "http://api.test" in str(error.value)
    assert "injoignable" in str(error.value)


def test_unexpected_server_error_is_reported_with_its_status():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with pytest.raises(ApiError) as error:
        make_client(handler).suggest("x")

    assert error.value.status_code == 500
    assert "500" in str(error.value)


def test_suggest_batch_sends_the_file_and_form_fields_as_multipart():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["content_type"] = request.headers["content-type"]
        seen["body"] = request.content
        rows = [{"row": 1, "title": "t", "tags": [{"tag": "php", "score": 0.5}], "error": None}]
        return httpx.Response(200, json={"model": "classic", "model_revision": "abc", "rows": rows})

    result = make_client(handler).suggest_batch(
        b"title\nt\n", filename="titles.csv", model="bert", k=2, min_score=0.25
    )

    assert seen["url"] == "http://api.test/api/suggestions/batch"
    assert seen["content_type"].startswith("multipart/form-data")
    body = seen["body"].decode()
    assert 'name="file"; filename="titles.csv"' in body
    assert "title\nt\n" in body
    for name, value in [("model", "bert"), ("k", "2"), ("min_score", "0.25")]:
        assert f'name="{name}"\r\n\r\n{value}\r\n' in body
    assert result["rows"][0]["tags"][0]["tag"] == "php"


def test_models_returns_the_description_of_the_models():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path == "/api/models"
        return httpx.Response(200, json={"classic": {"revision": "r1"}})

    assert make_client(handler).models() == {"classic": {"revision": "r1"}}


# --- Fusion des résultats du batch avec le fichier d'origine -------------------------------


def test_merge_attaches_tags_and_errors_to_the_original_rows():
    original = b"id;title;note\n1;How to use c#?;a\n2;;b\n3;NA;c\n"
    rows = [
        {
            "row": 1,
            "title": "How to use c#?",
            "tags": [{"tag": "c#", "score": 0.91}, {"tag": ".net", "score": 0.3}],
            "error": None,
        },
        {"row": 2, "title": "", "tags": [], "error": "Titre vide"},
        {"row": 3, "title": "NA", "tags": [{"tag": "null", "score": 0.5}], "error": None},
    ]

    merged = merge_batch_results(original, rows)

    assert list(merged.columns) == ["id", "title", "note", "suggested_tags", "suggested_scores", "error"]
    assert merged["id"].tolist() == ["1", "2", "3"]
    assert merged["title"].tolist() == ["How to use c#?", "", "NA"]
    assert merged["suggested_tags"].tolist() == ["c#; .net", "", "null"]
    assert merged["suggested_scores"].tolist() == ["0.910; 0.300", "", "0.500"]
    assert merged["error"].tolist() == ["", "Titre vide", ""]


def test_merge_accepts_a_bom_and_a_comma_separator_and_matches_rows_by_number_not_order():
    original = "﻿title,extra\n\"a, b\",x\nsecond,y\n".encode()
    rows = [
        {"row": 2, "title": "second", "tags": [{"tag": "php", "score": 1.0}], "error": None},
        {"row": 1, "title": "a, b", "tags": [], "error": None},
    ]

    merged = merge_batch_results(original, rows)

    assert list(merged.columns[:2]) == ["title", "extra"]
    assert merged["title"].tolist() == ["a, b", "second"]
    assert merged["suggested_tags"].tolist() == ["", "php"]


def test_merge_leaves_empty_results_for_rows_the_api_did_not_return():
    merged = merge_batch_results(b"title\na\nb\n", [{"row": 1, "title": "a", "tags": [], "error": None}])

    assert len(merged) == 2
    assert merged["error"].tolist() == ["", ""]


# --- Métriques de test (GET /api/models) ---------------------------------------------------


def test_metrics_table_lists_the_main_test_metrics_of_each_model_and_ignores_nested_values():
    payload = {
        "classic": {
            "revision": "r1",
            "vocabulary": ["python"],
            "metrics": {"precision@3": 0.342, "f1_micro": 0.457, "C": 10, "val_f1_micro_by_C": {"1": 0.4}},
        },
        "bert": {"revision": "r2", "vocabulary": [], "metrics": {"precision@3": 0.335}},
    }

    table = metrics_table(payload)

    assert table.loc["classic", "precision@3"] == 0.342
    assert table.loc["classic", "f1_micro"] == 0.457
    assert table.loc["bert", "precision@3"] == 0.335
    assert "val_f1_micro_by_C" not in table.columns
    assert "C" not in table.columns


def test_metrics_caption_gives_the_number_of_tags_of_each_model():
    models = {"classic": {"vocabulary": ["a", "b"]}, "bert": {"vocabulary": ["a", "b"]}}

    caption = metrics_caption(models, {"classic": "Classique", "bert": "BERT"})

    assert caption == "Mesurées sur le test historique. Tags connus : Classique : 2 ; BERT : 2."


def test_metrics_caption_warns_when_the_models_do_not_know_the_same_number_of_tags():
    models = {"classic": {"vocabulary": ["a", "b", "c"]}, "bert": {"vocabulary": ["a"]}}

    caption = metrics_caption(models, {})

    assert "classic : 3 ; bert : 1" in caption
    assert "ne comparez pas leurs chiffres directement" in caption


def test_metrics_table_is_empty_when_the_payload_has_no_metrics():
    assert metrics_table({}).empty
    assert metrics_table({"classic": {"revision": "r1"}}).empty
