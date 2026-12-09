"""Tests de `POST /api/suggestions/batch` (ADR-0011, ADR-0013) avec de faux suggesteurs.

Numéro de ligne (`row`) : 1 = première ligne de données après l'en-tête.
"""

from fakes import make_registry
from fastapi.testclient import TestClient

from tag_suggest.api.app import create_app
from tag_suggest.api.deps import get_registry
from tag_suggest.paths import DEFAULT_CSV

BATCH_URL = "/api/suggestions/batch"


def upload(client, content, data=None, filename="titles.csv"):
    if isinstance(content, str):
        content = content.encode("utf-8")
    return client.post(BATCH_URL, files={"file": (filename, content, "text/csv")}, data=data or {})


def test_comma_separated_csv_gets_one_suggestion_per_row(client):
    response = upload(client, "title\nHow to use c# generics\nParse json in python\n")

    assert response.status_code == 200
    top3 = [
        {"tag": "c#", "score": 0.9},
        {"tag": "python", "score": 0.6},
        {"tag": ".net", "score": 0.3},
    ]
    assert response.json() == {
        "model": "classic",
        "model_revision": "rev-classic",
        "rows": [
            {"row": 1, "title": "How to use c# generics", "tags": top3, "error": None},
            {"row": 2, "title": "Parse json in python", "tags": top3, "error": None},
        ],
    }


def titles_of(response):
    return [row["title"] for row in response.json()["rows"]]


def test_semicolon_separated_csv_from_french_excel_is_accepted(client):
    response = upload(client, "id;title;author\n1;Parse json in python;Zoé\n2;How to use c# generics;Léa\n")

    assert response.status_code == 200
    assert titles_of(response) == ["Parse json in python", "How to use c# generics"]


def test_utf8_bom_is_ignored_so_the_title_column_is_found(client):
    response = upload(client, b"\xef\xbb\xbftitle;id\nParse json in python;1\n")

    assert response.status_code == 200
    assert titles_of(response) == ["Parse json in python"]


def test_utf8_without_bom_keeps_accents(client):
    response = upload(client, "title\nComment déclarer une variable en Python ?\n")

    assert titles_of(response) == ["Comment déclarer une variable en Python ?"]


def test_titles_with_commas_in_quotes_stay_whole(client):
    response = upload(client, 'id,title\n1,"Sort a list, then dedupe it"\n2,"He said ""hi"", twice"\n')

    assert titles_of(response) == ["Sort a list, then dedupe it", 'He said "hi", twice']


def test_titles_with_semicolons_in_quotes_stay_whole(client):
    response = upload(client, 'id;title\n1;"a; b, c"\n')

    assert titles_of(response) == ["a; b, c"]


def test_na_and_null_titles_stay_text_and_reach_the_model(client, classic):
    response = upload(client, "title\nNA\nnull\nNone\nnan\n")

    assert titles_of(response) == ["NA", "null", "None", "nan"]
    assert [row["error"] for row in response.json()["rows"]] == [None] * 4
    assert classic.titles_seen == ["NA", "null", "None", "nan"]


def test_other_columns_are_ignored_and_title_can_be_anywhere(client):
    response = upload(client, "score,title,tags\n5,Parse json,python\n")

    assert titles_of(response) == ["Parse json"]


def test_form_fields_select_model_k_and_min_score(client):
    response = upload(client, "title\nParse json\n", data={"model": "bert", "k": "2", "min_score": "0.5"})

    body = response.json()
    assert response.status_code == 200
    assert body["model"] == "bert"
    assert body["model_revision"] == "rev-bert"
    assert body["rows"][0]["tags"] == [{"tag": "python", "score": 0.8}]


def test_k_limits_tags_of_every_row(client):
    response = upload(client, "title\na\nb\n", data={"k": "1"})

    assert [len(row["tags"]) for row in response.json()["rows"]] == [1, 1]


def test_empty_title_is_an_error_on_its_row_and_other_rows_are_processed(client, classic):
    response = upload(client, "id,title\n1,first\n2,\n3,   \n4,last\n")

    rows = response.json()["rows"]
    assert response.status_code == 200
    assert [row["row"] for row in rows] == [1, 2, 3, 4]
    assert [row["error"] is not None for row in rows] == [False, True, True, False]
    assert rows[1]["tags"] == [] and rows[2]["tags"] == []
    assert classic.titles_seen == ["first", "last"]


def test_title_over_150_characters_is_an_error_on_its_row(client, classic):
    response = upload(client, f"title\n{'a' * 150}\n{'a' * 151}\nok\n")

    rows = response.json()["rows"]
    assert [row["error"] is not None for row in rows] == [False, True, False]
    assert len(classic.titles_seen) == 2


def test_titles_are_stripped_like_the_single_title_route(client, classic):
    response = upload(client, 'title\n"  padded  "\n' + "a" * 148 + "  \n")

    assert [row["error"] for row in response.json()["rows"]] == [None, None]
    assert classic.titles_seen[0] == "padded"
    assert titles_of(response)[0] == "padded"


def test_row_without_value_for_the_title_column_is_an_error(client):
    response = upload(client, "id,title\n1,first\n2\n")

    rows = response.json()["rows"]
    assert response.status_code == 200
    assert rows[0]["error"] is None
    assert rows[1]["error"] is not None and rows[1]["tags"] == []


def test_a_file_with_only_invalid_rows_is_processed_without_calling_the_model(client, classic, monkeypatch):
    def refuse_empty(titles, k=3):
        assert titles, "suggest() appelé sans titre"

    monkeypatch.setattr(classic, "suggest", refuse_empty)

    response = upload(client, "title\n\n \n")

    assert response.status_code == 200
    assert [row["error"] is not None for row in response.json()["rows"]] == [True, True]


def test_titles_are_sent_to_the_model_in_chunks_and_order_is_kept(client, classic, monkeypatch):
    chunk_sizes = []
    original = classic.suggest

    def spy(titles, k=3):
        chunk_sizes.append(len(titles))
        return original(titles, k)

    monkeypatch.setattr(classic, "suggest", spy)
    monkeypatch.setenv("TAG_SUGGEST_CHUNK_SIZE", "2")

    response = upload(client, "title\n" + "\n".join(f"t{i}" for i in range(5)) + "\n")

    assert chunk_sizes == [2, 2, 1]
    assert titles_of(response) == ["t0", "t1", "t2", "t3", "t4"]
    assert classic.titles_seen == ["t0", "t1", "t2", "t3", "t4"]


def test_blank_lines_count_as_rows_except_at_the_end_of_the_file(client):
    response = upload(client, "title\nfirst\n\nthird\n\n\n")

    rows = response.json()["rows"]
    assert [(row["row"], row["error"] is not None) for row in rows] == [(1, False), (2, True), (3, False)]


def test_trailing_row_with_an_empty_title_is_kept_in_a_multi_column_file(client):
    response = upload(client, "id,title\n1,first\n2,\n")

    assert [row["row"] for row in response.json()["rows"]] == [1, 2]
    assert response.json()["rows"][1]["error"] is not None


# --- 422 : fichier inexploitable ---------------------------------------------------------------


def test_missing_title_column_is_a_422_naming_the_column(client):
    response = upload(client, "id,name\n1,x\n")

    assert response.status_code == 422
    assert "title" in response.json()["detail"]


def test_title_column_name_is_case_sensitive_and_exact(client):
    assert upload(client, "Title,id\nx,1\n").status_code == 422


def test_latin1_file_is_a_422_about_utf8(client):
    response = upload(client, "title\nComment déclarer une variable ?\n".encode("latin-1"))

    assert response.status_code == 422
    assert "UTF-8" in response.json()["detail"]


def test_empty_file_is_a_422(client):
    response = upload(client, b"")

    assert response.status_code == 422
    assert "vide" in response.json()["detail"]


def test_file_with_only_a_bom_or_blank_lines_is_a_422(client):
    assert upload(client, b"\xef\xbb\xbf").status_code == 422
    assert upload(client, "\n\n").status_code == 422


def test_header_only_file_returns_no_rows(client):
    response = upload(client, "title\n")

    assert response.status_code == 200
    assert response.json()["rows"] == []


def test_missing_file_is_a_422_on_file(client):
    response = client.post(BATCH_URL, data={"k": "3"})

    assert response.status_code == 422
    assert any("file" in error["loc"] for error in response.json()["detail"])


# --- 413 : limites de taille et de lignes ------------------------------------------------------


def test_file_over_the_size_limit_is_a_413(client, monkeypatch):
    monkeypatch.setenv("TAG_SUGGEST_BATCH_MAX_BYTES", "50")

    response = upload(client, "title\n" + "a" * 60 + "\n")

    assert response.status_code == 413
    assert "50" in response.json()["detail"]


def test_file_of_exactly_the_size_limit_is_accepted(client, monkeypatch):
    content = b"title\nabcdef\n"
    monkeypatch.setenv("TAG_SUGGEST_BATCH_MAX_BYTES", str(len(content)))

    assert upload(client, content).status_code == 200
    monkeypatch.setenv("TAG_SUGGEST_BATCH_MAX_BYTES", str(len(content) - 1))
    assert upload(client, content).status_code == 413


def test_file_over_the_row_limit_is_a_413(client, monkeypatch):
    monkeypatch.setenv("TAG_SUGGEST_BATCH_MAX_ROWS", "3")

    response = upload(client, "title\na\nb\nc\nd\n")

    assert response.status_code == 413
    assert "3" in response.json()["detail"]


def test_file_of_exactly_the_row_limit_is_accepted(client, monkeypatch):
    monkeypatch.setenv("TAG_SUGGEST_BATCH_MAX_ROWS", "3")

    assert upload(client, "title\na\nb\nc\n").status_code == 200


def test_default_limits_are_1_mb_and_1000_rows(client):
    assert upload(client, "title\n" + "a\n" * 1000).status_code == 200
    assert upload(client, "title\n" + "a\n" * 1001).status_code == 413
    assert upload(client, "title\n" + "a" * 1_000_000).status_code == 413


def test_invalid_limit_in_the_environment_falls_back_to_the_default(client, monkeypatch):
    monkeypatch.setenv("TAG_SUGGEST_BATCH_MAX_ROWS", "beaucoup")
    monkeypatch.setenv("TAG_SUGGEST_BATCH_MAX_BYTES", "0")

    assert upload(client, "title\na\nb\n").status_code == 200


def test_lab_csv_is_refused(client):
    response = upload(client, DEFAULT_CSV.read_bytes(), filename=DEFAULT_CSV.name)

    assert response.status_code == 413


# --- 422 : paramètres de formulaire (même validation que la route d'un titre) -------------------

CSV = "title\nParse json\n"


def assert_422_on(response, field):
    assert response.status_code == 422
    assert any(field in error["loc"] for error in response.json()["detail"])


def test_unknown_model_is_rejected(client):
    assert_422_on(upload(client, CSV, data={"model": "gpt"}), "model")


def test_k_out_of_bounds_is_rejected(client):
    for k in ["0", "-1", "11", "abc"]:
        assert_422_on(upload(client, CSV, data={"k": k}), "k")


def test_min_score_out_of_bounds_is_rejected(client):
    for min_score in ["-0.1", "1.1", "abc"]:
        assert_422_on(upload(client, CSV, data={"min_score": min_score}), "min_score")


def test_invalid_form_field_is_rejected_even_when_the_file_is_fine(client, classic):
    upload(client, CSV, data={"k": "99"})

    assert classic.titles_seen == []


def test_model_not_loaded_is_a_503(classic):
    app = create_app(load_models=False)
    app.dependency_overrides[get_registry] = lambda: make_registry(classic=classic)

    assert upload(TestClient(app), CSV, data={"model": "bert"}).status_code == 503


def test_batch_route_is_documented_in_openapi(client):
    paths = client.get("/api/openapi.json").json()["paths"]

    assert "multipart/form-data" in paths[BATCH_URL]["post"]["requestBody"]["content"]
