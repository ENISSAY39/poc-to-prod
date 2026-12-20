"""L'interface Streamlit s'exécute de bout en bout sur une API simulée (`AppTest`, sans réseau).

On remplace les méthodes de `TagSuggestClient` : la mise en page ne voit que ce client. Le widget
d'upload n'est pas pris en charge par `AppTest` : l'onglet « Fichier » est vérifié à la main.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tag_suggest.ui import client as client_module
from tag_suggest.ui.client import ApiError

APP = str(Path(client_module.__file__).with_name("app.py"))

MODELS = {
    "classic": {"revision": "r1", "vocabulary": ["python"], "metrics": {"precision@3": 0.342}},
    "bert": {"revision": "r2", "vocabulary": ["python"], "metrics": {"precision@3": 0.335}},
}


@pytest.fixture
def api(monkeypatch):
    calls = []

    def suggest(self, title, *, model="classic", k=3, min_score=0.0):
        calls.append({"title": title, "model": model, "k": k, "min_score": min_score})
        tags = [{"tag": f"{model}-tag", "score": 0.8}]
        return {"model": model, "model_revision": f"rev-{model}", "tags": tags}

    monkeypatch.setattr(client_module.TagSuggestClient, "suggest", suggest)
    monkeypatch.setattr(client_module.TagSuggestClient, "models", lambda self: MODELS)
    return calls


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30).run()


def test_single_title_uses_the_classic_model_with_k_3_by_default(api):
    app = run_app()
    app.text_input[0].set_value("How to use c#?")
    app.button[0].click().run()

    assert not app.exception
    assert api == [{"title": "How to use c#?", "model": "classic", "k": 3, "min_score": 0.0}]
    assert "classic-tag" in str(app.dataframe[0].value)


def test_compare_asks_both_models_for_the_same_title(api):
    app = run_app()
    app.toggle[0].set_value(True).run()  # developer mode: the settings are hidden by default
    app.text_input[0].set_value("python list")
    app.checkbox[0].check()
    app.button[0].click().run()

    assert not app.exception
    assert [call["model"] for call in api] == ["classic", "bert"]
    assert {call["title"] for call in api} == {"python list"}


def test_the_developer_mode_says_how_many_tags_each_model_knows(api):
    app = run_app()
    app.toggle[0].set_value(True).run()

    assert any("Tags connus" in caption.value for caption in app.caption)


def test_only_the_developer_mode_links_to_the_retraining_history(api):
    link = "docs/historique-modeles.md"
    app = run_app()
    assert not any(link in caption.value for caption in app.caption)

    app.toggle[0].set_value(True).run()

    assert not app.exception
    assert any(link in caption.value for caption in app.caption)


def test_api_error_is_displayed_as_a_message(api, monkeypatch):
    def refuse(self, title, **params):
        raise ApiError("Requête refusée par l'API.\ntitle : trop long", 422)

    monkeypatch.setattr(client_module.TagSuggestClient, "suggest", refuse)
    app = run_app()
    app.text_input[0].set_value("x")
    app.button[0].click().run()

    assert not app.exception
    assert "trop long" in app.error[0].value
