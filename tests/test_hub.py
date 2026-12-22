"""Publication et téléchargement des artefacts sur le HF Hub (ADR-0003), sans réseau.

Les fonctions de huggingface_hub sont remplacées par des enregistreurs : on vérifie ce que
nos commandes leur demandent, pas ce que le Hub répond.
"""

import json
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from retrain_support import WEIGHTS_REVISION, keep_temporary_folders
from tiny_onnx import save_tiny_onnx

from tag_suggest import hub
from tag_suggest.models import load_artifact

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


# --- champs du dataset dans le fichier d'épinglage (ticket #21) ------------------------------

DATASET_REVISION = "fedcba9876543210fedcba9876543210fedcba98"


def write_full_pin(path, **overrides):
    content = {
        "repo_id": "someone/models",
        "revision": REVISION,
        "dataset_repo_id": "someone/data",
        "dataset_revision": DATASET_REVISION,
        **overrides,
    }
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_the_dataset_pin_is_read_from_the_pin_file(tmp_path):
    pin_file = write_full_pin(tmp_path / "models.lock.json")

    pin = hub.read_dataset_pin(pin_file)

    assert pin == hub.DatasetPin(repo_id="someone/data", revision=DATASET_REVISION)


def test_a_pin_file_without_dataset_fields_has_nothing_pinned(tmp_path):
    pin_file = write_pin(tmp_path / "models.lock.json")  # comme avant le ticket #21

    assert hub.read_dataset_pin(pin_file) == hub.DatasetPin(repo_id=None, revision=None)


@pytest.mark.parametrize("revision", [None, ""])
def test_a_null_dataset_revision_is_not_pinned(tmp_path, revision):
    pin_file = write_full_pin(tmp_path / "models.lock.json", dataset_revision=revision)

    assert hub.read_dataset_pin(pin_file).revision is None


def test_the_weights_pin_ignores_the_dataset_fields_even_when_they_are_unusable(tmp_path):
    pin_file = write_full_pin(tmp_path / "models.lock.json", dataset_repo_id=42, dataset_revision=["?"])

    assert hub.read_pin(pin_file) == hub.Pin(repo_id="someone/models", revision=REVISION)
    assert hub.pinned_revision(pin_file) == REVISION


def test_an_unusable_dataset_field_is_an_explicit_error_for_the_dataset_only(tmp_path):
    pin_file = write_full_pin(tmp_path / "models.lock.json", dataset_repo_id=42)

    with pytest.raises(hub.HubError, match="dataset_repo_id"):
        hub.read_dataset_pin(pin_file)


def test_the_versioned_pin_file_names_a_dataset_repo():
    pin = hub.read_dataset_pin()

    assert "/" in pin.repo_id  # la révision change à chaque publication : on ne la teste pas


def test_pinning_the_weights_keeps_the_dataset_fields(tmp_path):
    pin_file = write_full_pin(tmp_path / "models.lock.json")
    new_revision = "1" * 40

    hub.write_pin(hub.Pin(repo_id="someone/models", revision=new_revision), pin_file)

    assert hub.pinned_revision(pin_file) == new_revision
    assert hub.read_dataset_pin(pin_file) == hub.DatasetPin("someone/data", DATASET_REVISION)


def test_pinning_the_dataset_keeps_the_weights_fields(tmp_path):
    pin_file = write_full_pin(tmp_path / "models.lock.json", dataset_revision=None)

    hub.write_dataset_pin(hub.DatasetPin(repo_id="someone/data", revision=DATASET_REVISION), pin_file)

    assert hub.read_dataset_pin(pin_file).revision == DATASET_REVISION
    assert hub.read_pin(pin_file) == hub.Pin(repo_id="someone/models", revision=REVISION)


def test_writing_a_pin_keeps_the_fields_it_does_not_know(tmp_path):
    pin_file = write_full_pin(tmp_path / "models.lock.json", note="à garder")

    hub.write_dataset_pin(hub.DatasetPin(repo_id="someone/data", revision=None), pin_file)

    assert json.loads(pin_file.read_text(encoding="utf-8"))["note"] == "à garder"


def test_the_pin_file_is_written_with_unix_line_endings_whatever_the_platform(tmp_path):
    pin_file = write_full_pin(tmp_path / "models.lock.json")

    hub.write_dataset_pin(hub.DatasetPin(repo_id="someone/data", revision=DATASET_REVISION), pin_file)

    content = pin_file.read_bytes()
    assert content.endswith(b"}\n")
    assert b"\r" not in content


def test_a_failed_write_leaves_the_pin_file_untouched_and_no_temporary_file(tmp_path, monkeypatch):
    pin_file = write_full_pin(tmp_path / "models.lock.json")
    before = pin_file.read_bytes()

    def failing_replace(source, destination):
        raise OSError("disque plein")

    monkeypatch.setattr(hub.os, "replace", failing_replace)

    with pytest.raises(OSError, match="disque plein"):
        hub.write_dataset_pin(hub.DatasetPin(repo_id="someone/data", revision="2" * 40), pin_file)

    assert pin_file.read_bytes() == before
    assert [path.name for path in tmp_path.iterdir()] == ["models.lock.json"]


def test_publishing_the_weights_with_pin_keeps_the_dataset_fields(tmp_path, upload_calls, valid_artifact):
    pin_file = write_full_pin(tmp_path / "models.lock.json", revision=None)

    hub.publish("classic", tmp_path / "artifacts", pin_file, pin=True)

    assert hub.pinned_revision(pin_file) == REVISION
    assert hub.read_dataset_pin(pin_file) == hub.DatasetPin("someone/data", DATASET_REVISION)


# --- un modèle remplacé par un autre type ne laisse pas d'anciens fichiers ---------------------


def test_publishing_an_onnx_bert_removes_the_old_weights_and_nothing_else(tmp_path, hub_fake):
    for path in ("bert/model.safetensors", "bert/config.json", "bert/sub/old.txt", "classic/model.joblib"):
        target = hub_fake.published / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"old")
    (hub_fake.published / "README.md").write_bytes(b"card")
    save_tiny_onnx(tmp_path / "artifacts" / "bert")
    pin_file = write_pin(tmp_path / "models.lock.json", revision=WEIGHTS_REVISION)

    hub.publish("bert", tmp_path / "artifacts", pin_file, pin=True)

    onnx_files = {"bert/manifest.json", "bert/model.onnx", "bert/tokenizer.json"}
    assert set(hub_fake.tree) == {"README.md", "classic/model.joblib"} | onnx_files

    # Et le téléchargement habituel suffit : ce qu'il ramène se charge et suggère.
    dest = hub.download(tmp_path / "downloaded", pin_file, models=["bert"])
    assert {p.name for p in (dest / "bert").iterdir()} == {"manifest.json", "model.onnx", "tokenizer.json"}
    assert load_artifact(dest / "bert").suggest(["snake"], 1)[0][0][0] == "python"


# --- plusieurs modèles en un commit : la révision épinglée, plus les modèles publiés -------------

PINNED_BERT = {"bert/manifest.json": b"old manifest", "bert/sub/weights.bin": b"old weights"}


@pytest.fixture
def pinned_repo(tmp_path, hub_fake):
    """Une révision épinglée avec les deux modèles, puis une tête de repo dont le BERT est un autre."""
    for path, content in {"classic/model.joblib": b"old classic", **PINNED_BERT}.items():
        target = hub_fake.published / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    hub_fake.upload_folder(folder_path=save_tiny_onnx(tmp_path / "other"), path_in_repo="bert")
    hub_fake.uploads.clear()
    return write_pin(tmp_path / "models.lock.json", revision=WEIGHTS_REVISION)


def folder(tree: dict[str, bytes], model: str) -> dict[str, bytes]:
    return {path: content for path, content in tree.items() if path.startswith(f"{model}/")}


def test_publishing_one_model_gives_the_other_back_as_it_is_at_the_pinned_revision(
    pinned_repo, hub_fake, valid_artifact
):
    directory, loaded = valid_artifact

    revision = hub.publish_models({"classic": directory}, card="fiche", pin_path=pinned_repo)

    assert revision == hub_fake.head
    assert hub_fake.tree == {"classic/manifest.json": b"{}", "README.md": b"fiche", **PINNED_BERT}
    (upload,) = hub_fake.uploads  # un seul commit, sans les fichiers que la tête du repo avait en plus
    assert upload["deleted"] == ["bert/model.onnx", "bert/tokenizer.json", "classic/model.joblib"]
    assert upload["commit_message"] == "Publish the classic artifact and the model card"
    assert loaded == [directory]  # le modèle remis tel quel n'est pas rouvert


def test_a_model_absent_from_the_pinned_revision_is_absent_from_the_new_one(
    tmp_path, hub_fake, valid_artifact
):
    (hub_fake.published / "classic").mkdir()
    (hub_fake.published / "classic" / "model.joblib").write_bytes(b"old classic")
    hub_fake.upload_folder(folder_path=save_tiny_onnx(tmp_path / "other"), path_in_repo="bert")
    pin_file = write_pin(tmp_path / "models.lock.json", revision=WEIGHTS_REVISION)

    hub.publish_models({"classic": valid_artifact[0]}, pin_path=pin_file)

    assert set(hub_fake.tree) == {"classic/manifest.json"}


def test_without_a_pinned_revision_the_other_model_stays_as_it_is_in_the_repo(
    pinned_repo, hub_fake, valid_artifact
):
    write_pin(pinned_repo, revision=None)
    before = folder(hub_fake.tree, "bert")

    hub.publish_models({"classic": valid_artifact[0]}, pin_path=pinned_repo)

    assert folder(hub_fake.tree, "bert") == before
    assert hub_fake.downloads == []


def test_a_folder_left_behind_after_the_commit_does_not_hide_the_publication(
    pinned_repo, hub_fake, valid_artifact, tmp_path, monkeypatch
):
    keep_temporary_folders(monkeypatch, tmp_path, "tag-suggest-publish-")

    revision = hub.publish_models({"classic": valid_artifact[0]}, pin_path=pinned_repo)

    assert revision == hub_fake.head  # le commit est fait : sa révision est rendue
    assert list(tmp_path.glob("tag-suggest-publish-*"))  # le dossier est resté là


def test_publishing_every_model_downloads_nothing(pinned_repo, hub_fake, valid_artifact):
    directory, _ = valid_artifact

    hub.publish_models({"classic": directory, "bert": directory}, pin_path=pinned_repo)

    assert set(hub_fake.tree) == {"classic/manifest.json", "bert/manifest.json"}
    assert hub_fake.downloads == []


# --- le droit d'écrire dans le repo des poids ---------------------------------------------------------


def http_error(error_class, status):
    """Une erreur du Hub, construite sans réseau."""
    response = SimpleNamespace(status_code=status, headers={}, text="", request=SimpleNamespace())
    return error_class(f"{status} Client Error", response=response)


def test_the_write_access_is_checked_on_the_pinned_weights_repo(tmp_path, hub_fake):
    pin_file = write_pin(tmp_path / "models.lock.json", repo_id="someone/weights")

    hub.require_write_access(pin_file)

    (check,) = hub_fake.auth_checks
    assert check["repo_id"] == "someone/weights"
    assert check["write"] is True
    assert check.get("repo_type", "model") == "model"
    assert not check.get("token")  # celui de la machine, jamais écrit par le code


def test_without_a_token_nothing_is_asked_from_the_hub(tmp_path, hub_fake, monkeypatch):
    monkeypatch.setattr(hub, "get_token", lambda: None)

    with pytest.raises(hub.HubError, match="HF_TOKEN"):
        hub.require_write_access(write_pin(tmp_path / "models.lock.json"))

    assert hub_fake.auth_checks == []


@pytest.mark.parametrize(
    "error",
    [
        http_error(HfHubHTTPError, 403),
        http_error(HfHubHTTPError, 401),
        http_error(RepositoryNotFoundError, 404),
    ],
)
def test_a_token_that_cannot_write_is_refused_with_what_to_do(tmp_path, hub_fake, error):
    hub_fake.write_denied = error

    with pytest.raises(hub.HubError) as refused:
        hub.require_write_access(write_pin(tmp_path / "models.lock.json"))

    message = str(refused.value)
    for text in ("someone/models", "écrire", "HF_TOKEN", "--no-publish", str(error.response.status_code)):
        assert text in message


def test_a_write_access_that_cannot_be_checked_is_refused_too(tmp_path, hub_fake):
    hub_fake.write_denied = ConnectionError("réseau coupé")

    with pytest.raises(hub.HubError, match="réseau coupé"):
        hub.require_write_access(write_pin(tmp_path / "models.lock.json"))
