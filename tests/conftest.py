"""Fixtures communes aux tests de l'API : client HTTP et registre de faux suggesteurs."""

import pytest
from fakes import BERT_SCORES, CLASSIC_SCORES, FakeSuggester, RecordingSuggester, make_registry
from fastapi.testclient import TestClient

from tag_suggest.api.app import create_app
from tag_suggest.api.deps import get_registry


@pytest.fixture
def classic():
    return RecordingSuggester(CLASSIC_SCORES)


@pytest.fixture
def registry(classic):
    return make_registry(classic, FakeSuggester(BERT_SCORES))


@pytest.fixture
def client(registry):
    app = create_app(load_models=False)
    app.dependency_overrides[get_registry] = lambda: registry
    return TestClient(app)
