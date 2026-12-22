"""Fixtures communes aux tests de l'API : client HTTP et registre de faux suggesteurs."""

import os
from dataclasses import replace
from pathlib import Path

import pytest
from fakes import BERT_SCORES, CLASSIC_SCORES, FakeSuggester, RecordingSuggester, make_registry
from fastapi.testclient import TestClient
from retrain_support import (
    VOCABULARY,
    Bench,
    DatasetHubFake,
    GhFake,
    HubFake,
    make_posts,
    save_quick_distilbert,
)

from tag_suggest import dataset_hub, hub, memory, prepare, pullrequest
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


# --- `tag-suggest-retrain` : voir retrain_support.py ---------------------------------------------


@pytest.fixture
def dataset(tmp_path):
    """Un petit dataset préparé (6 tags, un test historique et un test récent) dans `tmp_path/dataset`."""
    posts, historical, recent = make_posts()
    prepared = prepare.prepare_dataset(posts, historical, seed=5, recent_test_ids=recent, min_tag_examples=5)
    assert sorted(prepared.vocabulary) == sorted(VOCABULARY)
    prepare.write_dataset(prepared, tmp_path / "dataset")
    return prepared


@pytest.fixture
def hub_fake(tmp_path, monkeypatch):
    """Le repo des poids du Hub remplacé ; le dataset, lui, ne doit jamais être publié par la commande."""

    def dataset_is_not_published(**kwargs):
        raise AssertionError("tag-suggest-retrain ne publie pas le dataset (c'est tag-suggest-dataset)")

    fake = HubFake(tmp_path / "hub" / "published")
    monkeypatch.setattr(hub, "snapshot_download", fake.snapshot_download)
    monkeypatch.setattr(hub, "upload_folder", fake.upload_folder)
    monkeypatch.setattr(hub, "auth_check", fake.auth_check)
    monkeypatch.setattr(dataset_hub, "upload_folder", dataset_is_not_published)
    monkeypatch.setattr(hub, "get_token", lambda: "hf_not_a_real_token")  # jamais le vrai token de la machine
    return fake


@pytest.fixture
def dataset_hub_fake(monkeypatch):
    fake = DatasetHubFake()
    monkeypatch.setattr(dataset_hub, "snapshot_download", fake.snapshot_download)
    monkeypatch.setattr(dataset_hub, "get_token", lambda: fake.token)
    return fake


@pytest.fixture
def gh_fake(monkeypatch):
    fake = GhFake()
    monkeypatch.setattr(pullrequest, "run_gh", fake.run)
    return fake


@pytest.fixture(autouse=False)
def isolated_git(monkeypatch):
    """Git sans la configuration de la machine (ni hook, ni signature) et avec une identité de test."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")


@pytest.fixture
def memory_fake(monkeypatch):
    """Le sous-processus de mesure remplacé : renvoie `peak_mb` et note ce qu'on lui a demandé."""
    calls = []

    class Probe:
        peak_mb = 150.0
        error: str | None = None

    def measure(artifact_dir, titles):
        calls.append((Path(artifact_dir), list(titles)))
        if Probe.error:
            raise memory.MemoryMeasureError(Probe.error)
        return memory.PeakMemory(peak_mb=Probe.peak_mb, titles=len(titles))

    real_measure = memory.measure_peak_memory
    monkeypatch.setattr(memory, "measure_peak_memory", measure)
    Probe.calls = calls
    Probe.use_the_real_process = staticmethod(
        lambda: monkeypatch.setattr(memory, "measure_peak_memory", real_measure)
    )
    return Probe


@pytest.fixture(scope="session")
def quick_distilbert(tmp_path_factory):
    directory = tmp_path_factory.mktemp("pretrained") / "distilbert"
    save_quick_distilbert(directory)
    return directory


@pytest.fixture
def tiny_distilbert(quick_distilbert, monkeypatch):
    """Remplace `distilbert-base-uncased` par un modèle minuscule, entraîné pour de vrai en deux secondes."""
    from tag_suggest.models import bert  # ici seulement : torch est long à importer

    tiny = replace(
        bert.RETRAINING_HYPERPARAMETERS,
        pretrained=str(quick_distilbert),
        encoder_learning_rate=3e-3,
        head_learning_rate=3e-3,
        batch_size=4,
        max_epochs=8,
    )
    monkeypatch.setattr(bert, "RETRAINING_HYPERPARAMETERS", tiny)


@pytest.fixture
def bench(tmp_path, dataset, hub_fake, dataset_hub_fake, gh_fake, memory_fake, isolated_git):
    return Bench(tmp_path)
