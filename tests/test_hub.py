"""Publication et téléchargement des artefacts sur le HF Hub (ADR-0003), sans réseau.

Les fonctions de huggingface_hub sont remplacées par des enregistreurs : on vérifie ce que
nos commandes leur demandent, pas ce que le Hub répond.
"""

import json

import pytest

from tag_suggest import hub

REVISION = "0123456789abcdef0123456789abcdef01234567"


def write_pin(path, repo_id="someone/models", revision=REVISION):
    path.write_text(json.dumps({"repo_id": repo_id, "revision": revision}), encoding="utf-8")
    return path


# --- fichier d'épinglage ---------------------------------------------------------------------


def test_pinned_revision_is_read_from_the_pin_file(tmp_path):
    pin_file = write_pin(tmp_path / "models.lock.json")

    assert hub.pinned_revision(pin_file) == REVISION


@pytest.mark.parametrize("revision", [None, ""])
def test_no_pinned_revision_is_none(tmp_path, revision):
    pin_file = write_pin(tmp_path / "models.lock.json", revision=revision)

    assert hub.pinned_revision(pin_file) is None


def test_the_versioned_pin_file_is_valid_and_names_a_repo():
    pin = hub.read_pin()

    assert "/" in pin.repo_id


def test_unreadable_pin_file_is_an_explicit_error(tmp_path):
    pin_file = tmp_path / "models.lock.json"
    pin_file.write_text("pas du json", encoding="utf-8")

    with pytest.raises(hub.HubError, match="models.lock.json"):
        hub.read_pin(pin_file)


# --- téléchargement --------------------------------------------------------------------------


@pytest.fixture
def snapshot_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(
        hub, "snapshot_download", lambda **kwargs: calls.append(kwargs) or kwargs["local_dir"]
    )
    return calls


def test_download_without_a_pinned_revision_fails_with_a_clear_message(tmp_path, snapshot_calls):
    pin_file = write_pin(tmp_path / "models.lock.json", revision=None)

    with pytest.raises(hub.HubError, match="aucune révision épinglée.*README"):
        hub.download(tmp_path / "artifacts", pin_file)

    assert snapshot_calls == []


def test_download_fetches_both_models_at_the_pinned_revision(tmp_path, snapshot_calls):
    pin_file = write_pin(tmp_path / "models.lock.json", repo_id="someone/models")

    hub.download(tmp_path / "artifacts", pin_file)

    assert len(snapshot_calls) == 1
    call = snapshot_calls[0]
    assert call["repo_id"] == "someone/models"
    assert call["revision"] == REVISION
    assert call["allow_patterns"] == ["classic/*", "bert/*"]
    assert call["local_dir"] == tmp_path / "artifacts"
    assert call.get("repo_type", "model") == "model"


def test_download_can_be_limited_to_one_model(tmp_path, snapshot_calls):
    pin_file = write_pin(tmp_path / "models.lock.json")

    hub.download(tmp_path / "artifacts", pin_file, models=["classic"])

    assert snapshot_calls[0]["allow_patterns"] == ["classic/*"]


@pytest.fixture
def download_calls(monkeypatch):
    calls = []

    def fake_download(dest, models):
        calls.append((dest, list(models)))
        return dest

    monkeypatch.setattr(hub, "download", fake_download)
    return calls


def test_download_command_passes_the_chosen_model(tmp_path, download_calls):
    hub.download_main(["--dest", str(tmp_path), "--model", "classic"])

    assert download_calls == [(tmp_path, ["classic"])]


def test_download_command_fetches_every_model_by_default(tmp_path, download_calls):
    hub.download_main(["--dest", str(tmp_path)])

    assert download_calls == [(tmp_path, list(hub.MODEL_NAMES))]


def test_download_never_needs_a_token(tmp_path, snapshot_calls):
    pin_file = write_pin(tmp_path / "models.lock.json")

    hub.download(tmp_path / "artifacts", pin_file)

    assert not snapshot_calls[0].get("token")


# --- publication -----------------------------------------------------------------------------


class FakeCommit:
    oid = REVISION


@pytest.fixture
def upload_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(hub, "upload_folder", lambda **kwargs: calls.append(kwargs) or FakeCommit())
    return calls


@pytest.fixture
def valid_artifact(monkeypatch, tmp_path):
    """Un dossier d'artefact que le chargeur accepte (le chargeur lui-même est testé ailleurs)."""
    loaded = []
    monkeypatch.setattr(hub, "load_artifact", lambda directory: loaded.append(directory))
    directory = tmp_path / "artifacts" / "classic"
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    return directory, loaded


def test_publish_uploads_the_model_folder_and_returns_the_commit_sha(tmp_path, upload_calls, valid_artifact):
    directory, loaded = valid_artifact
    pin_file = write_pin(tmp_path / "models.lock.json", repo_id="someone/models", revision=None)

    revision = hub.publish("classic", tmp_path / "artifacts", pin_file)

    assert revision == REVISION
    assert loaded == [directory]
    assert len(upload_calls) == 1
    call = upload_calls[0]
    assert call["repo_id"] == "someone/models"
    assert call["folder_path"] == directory
    assert call["path_in_repo"] == "classic"
    assert call.get("repo_type", "model") == "model"


def test_publish_does_not_hardcode_a_token(tmp_path, upload_calls, valid_artifact):
    pin_file = write_pin(tmp_path / "models.lock.json")

    hub.publish("classic", tmp_path / "artifacts", pin_file)

    assert not upload_calls[0].get("token")


def test_publish_leaves_the_pin_file_alone_by_default(tmp_path, upload_calls, valid_artifact):
    pin_file = write_pin(tmp_path / "models.lock.json", revision=None)

    hub.publish("classic", tmp_path / "artifacts", pin_file)

    assert hub.pinned_revision(pin_file) is None


def test_publish_with_pin_writes_the_new_revision_and_keeps_the_repo(tmp_path, upload_calls, valid_artifact):
    pin_file = write_pin(tmp_path / "models.lock.json", repo_id="someone/models", revision=None)

    hub.publish("classic", tmp_path / "artifacts", pin_file, pin=True)

    assert hub.pinned_revision(pin_file) == REVISION
    assert hub.read_pin(pin_file).repo_id == "someone/models"


def test_publish_refuses_an_invalid_artifact(tmp_path, upload_calls):
    (tmp_path / "artifacts" / "classic").mkdir(parents=True)  # dossier sans manifeste
    pin_file = write_pin(tmp_path / "models.lock.json", revision=None)

    with pytest.raises(hub.HubError, match="artefact"):
        hub.publish("classic", tmp_path / "artifacts", pin_file, pin=True)

    assert upload_calls == []
    assert hub.pinned_revision(pin_file) is None


def test_publish_refuses_a_missing_artifact_folder(tmp_path, upload_calls):
    pin_file = write_pin(tmp_path / "models.lock.json")

    with pytest.raises(hub.HubError, match="tag-suggest-train"):
        hub.publish("bert", tmp_path / "artifacts", pin_file)

    assert upload_calls == []
