"""Publication et téléchargement du dataset de réentraînement sur le HF Hub (ADR-0016), sans réseau.

Comme `test_hub.py` : les fonctions de huggingface_hub sont remplacées par des enregistreurs, on
vérifie ce que nos commandes leur demandent (et ce qu'elles refusent de faire), pas ce que le Hub
répond. Le dataset est un vrai dossier écrit par `prepare.write_dataset` dans `tmp_path`.
"""

from __future__ import annotations

import fnmatch
import json
import re
import shutil
import tomllib
from types import SimpleNamespace

import pandas as pd
import pytest
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError

from tag_suggest import dataset_hub, hub, prepare
from tag_suggest.paths import REPO_ROOT

WEIGHTS_REVISION = "0123456789abcdef0123456789abcdef01234567"
COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
TOKEN = "hf_not_a_real_token"
DATASET_REPO = "someone/data"


def hf_error(error_class, status):
    """Une erreur du Hub, construite sans réseau."""
    response = SimpleNamespace(status_code=status, headers={}, text="", request=SimpleNamespace())
    return error_class(f"{status} Client Error", response=response)


def make_dataset(directory):
    posts = pd.DataFrame(
        {
            "post_id": list(range(1, 21)),
            "date": None,
            "title": [f"Title number {i}" for i in range(1, 21)],
            "tags": [["python"] if i % 2 else ["java"] for i in range(1, 21)],
            "source": "lab1",
        }
    )
    dataset = prepare.prepare_dataset(
        posts, ["python", "java"], historical_test_ids=[1, 2, 3], recent_test_ids=[18, 19]
    )
    prepare.write_dataset(dataset, directory)
    return directory, dataset


@pytest.fixture
def dataset_dir(tmp_path):
    return make_dataset(tmp_path / "data" / "dataset")[0]


@pytest.fixture
def pin_file(tmp_path):
    path = tmp_path / "models.lock.json"
    path.write_text(
        json.dumps(
            {
                "repo_id": "someone/models",
                "revision": WEIGHTS_REVISION,
                "dataset_repo_id": DATASET_REPO,
                "dataset_revision": None,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture(autouse=True)
def token(monkeypatch):
    """Un token factice : un test ne lit jamais le vrai token de la machine."""
    holder = SimpleNamespace(value=TOKEN)
    monkeypatch.setattr(dataset_hub, "get_token", lambda: holder.value)
    return holder


@pytest.fixture
def repo_info(monkeypatch):
    """`dataset_info` du Hub : un repo privé existant, sauf si le test dit autre chose."""
    state = SimpleNamespace(calls=[], answer=SimpleNamespace(private=True))

    def fake_dataset_info(repo_id, **kwargs):
        state.calls.append({"repo_id": repo_id, **kwargs})
        if isinstance(state.answer, Exception):
            raise state.answer
        return state.answer

    monkeypatch.setattr(dataset_hub, "dataset_info", fake_dataset_info)
    return state


class FakeCommit:
    oid = COMMIT


@pytest.fixture
def upload_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(dataset_hub, "upload_folder", lambda **kwargs: calls.append(kwargs) or FakeCommit())
    return calls


# --- publication -----------------------------------------------------------------------------


def test_publish_uploads_the_whole_dataset_folder_to_the_private_dataset_repo(
    dataset_dir, pin_file, repo_info, upload_calls
):
    revision = dataset_hub.publish(dataset_dir, pin_file)

    assert revision == COMMIT
    assert len(upload_calls) == 1
    call = upload_calls[0]
    assert call["repo_id"] == DATASET_REPO
    assert call["repo_type"] == "dataset"
    assert call["folder_path"] == dataset_dir
    assert call["token"] == TOKEN
    assert repo_info.calls[0]["repo_id"] == DATASET_REPO


def test_publish_sends_the_whole_folder_whatever_files_it_holds(
    dataset_dir, pin_file, repo_info, upload_calls
):
    """Le test récent (`test_recent.jsonl`) est un fichier du dossier comme les autres : pas de liste."""
    assert (dataset_dir / "test_recent.jsonl").stat().st_size > 0
    dataset_dir.joinpath("another_part.jsonl").write_text("{}\n", encoding="utf-8")  # un futur fichier

    dataset_hub.publish(dataset_dir, pin_file)

    call = upload_calls[0]
    assert not call.get("allow_patterns")  # pas de liste de fichiers figée
    assert call.get("path_in_repo") in (None, "")  # à la racine du repo
    # Le commit reflète exactement le dossier : un fichier retiré en local l'est aussi dans le repo,
    # mais la fiche du dataset (README.md) créée à la main sur le Hub reste.
    deleted = call["delete_patterns"]
    for name in [*prepare.PART_FILES.values(), prepare.MANIFEST_FILE, "another_part.jsonl"]:
        assert any(fnmatch.fnmatch(name, pattern) for pattern in deleted), name
    assert not any(fnmatch.fnmatch("README.md", pattern) for pattern in deleted)


def test_publish_writes_the_data_fingerprint_in_the_commit_message(
    dataset_dir, pin_file, repo_info, upload_calls
):
    fingerprint = prepare.read_dataset(dataset_dir).revision

    dataset_hub.publish(dataset_dir, pin_file)

    assert fingerprint in upload_calls[0]["commit_message"]


def test_publish_refuses_a_public_dataset_repo(dataset_dir, pin_file, repo_info, upload_calls):
    repo_info.answer = SimpleNamespace(private=False)

    with pytest.raises(hub.HubError, match=r"public.*privé"):
        dataset_hub.publish(dataset_dir, pin_file, pin=True)

    assert upload_calls == []
    assert hub.read_dataset_pin(pin_file).revision is None


def test_publish_refuses_a_repo_whose_visibility_is_unknown(dataset_dir, pin_file, repo_info, upload_calls):
    repo_info.answer = SimpleNamespace(private=None)

    with pytest.raises(hub.HubError, match="privé"):
        dataset_hub.publish(dataset_dir, pin_file)

    assert upload_calls == []


def test_publish_never_creates_a_missing_repo_and_says_to_create_it_by_hand(
    dataset_dir, pin_file, repo_info, upload_calls
):
    repo_info.answer = hf_error(RepositoryNotFoundError, 404)

    with pytest.raises(hub.HubError, match=r"introuvable.*à la main.*privé") as error:
        dataset_hub.publish(dataset_dir, pin_file)

    assert DATASET_REPO in str(error.value)
    assert upload_calls == []


def test_publish_without_a_token_says_how_to_log_in_and_asks_nothing_from_the_hub(
    dataset_dir, pin_file, repo_info, upload_calls, token
):
    token.value = None

    with pytest.raises(hub.HubError, match=r"HF_TOKEN.*hf auth login"):
        dataset_hub.publish(dataset_dir, pin_file)

    assert repo_info.calls == []
    assert upload_calls == []


def test_publish_without_a_dataset_repo_in_the_pin_file_says_what_to_add(
    dataset_dir, pin_file, repo_info, upload_calls
):
    hub.write_dataset_pin(hub.DatasetPin(repo_id=None, revision=None), pin_file)

    with pytest.raises(hub.HubError, match="dataset_repo_id.*models.lock.json"):
        dataset_hub.publish(dataset_dir, pin_file)

    assert upload_calls == []


def test_publish_refuses_a_folder_that_is_not_a_prepared_dataset(tmp_path, pin_file, repo_info, upload_calls):
    with pytest.raises(hub.HubError, match="tag-suggest-prepare"):
        dataset_hub.publish(tmp_path / "missing", pin_file)

    assert upload_calls == []
    assert repo_info.calls == []


def test_publish_refuses_a_dataset_edited_after_its_preparation(
    dataset_dir, pin_file, repo_info, upload_calls
):
    path = dataset_dir / prepare.PART_FILES["train"]
    path.write_bytes(path.read_bytes().replace(b"Title", b"Titel"))

    with pytest.raises(hub.HubError, match="révision"):
        dataset_hub.publish(dataset_dir, pin_file)

    assert upload_calls == []


def test_publish_refuses_a_recent_test_edited_after_its_preparation(
    dataset_dir, pin_file, repo_info, upload_calls
):
    path = dataset_dir / "test_recent.jsonl"
    path.write_bytes(path.read_bytes().replace(b"Title", b"Titel"))

    with pytest.raises(hub.HubError, match="révision"):
        dataset_hub.publish(dataset_dir, pin_file)

    assert upload_calls == []


def test_publish_leaves_the_pin_file_alone_by_default(dataset_dir, pin_file, repo_info, upload_calls):
    before = pin_file.read_bytes()

    dataset_hub.publish(dataset_dir, pin_file)

    assert pin_file.read_bytes() == before


def test_publish_with_pin_writes_the_commit_and_keeps_the_weights_pin(
    dataset_dir, pin_file, repo_info, upload_calls
):
    dataset_hub.publish(dataset_dir, pin_file, pin=True)

    assert hub.read_dataset_pin(pin_file) == hub.DatasetPin(DATASET_REPO, COMMIT)
    assert hub.read_pin(pin_file) == hub.Pin("someone/models", WEIGHTS_REVISION)


# --- téléchargement --------------------------------------------------------------------------


@pytest.fixture
def pinned_file(pin_file):
    hub.write_dataset_pin(hub.DatasetPin(DATASET_REPO, COMMIT), pin_file)
    return pin_file


@pytest.fixture
def hub_dataset(tmp_path):
    """Le dataset tel que le Hub le sert à la révision épinglée."""
    return make_dataset(tmp_path / "remote")[0]


@pytest.fixture
def snapshot_calls(monkeypatch, hub_dataset):
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        shutil.copytree(hub_dataset, kwargs["local_dir"], dirs_exist_ok=True)
        return str(kwargs["local_dir"])

    monkeypatch.setattr(dataset_hub, "snapshot_download", fake_snapshot_download)
    return calls


def test_download_fetches_the_pinned_revision_of_the_private_dataset_with_the_token(
    tmp_path, pinned_file, snapshot_calls, hub_dataset
):
    dest = tmp_path / "data" / "dataset"

    result = dataset_hub.download(dest, pinned_file)

    assert result == dest
    assert len(snapshot_calls) == 1
    call = snapshot_calls[0]
    assert call["repo_id"] == DATASET_REPO
    assert call["repo_type"] == "dataset"
    assert call["revision"] == COMMIT
    assert call["local_dir"] == dest
    assert call["token"] == TOKEN
    assert not call.get("allow_patterns")  # le dossier en entier, test récent compris
    assert prepare.read_dataset(dest).revision == prepare.read_dataset(hub_dataset).revision


def test_download_keeps_every_file_of_the_folder(tmp_path, pinned_file, snapshot_calls, hub_dataset):
    dest = dataset_hub.download(tmp_path / "dataset", pinned_file)

    assert (dest / "test_recent.jsonl").exists()
    assert sorted(prepare.read_dataset(dest).recent["post_id"]) == [18, 19]  # le test récent est bien relu


def test_download_without_a_pinned_revision_fails_with_a_clear_message(tmp_path, pin_file, snapshot_calls):
    with pytest.raises(hub.HubError, match=r"aucune révision.*dataset.*tag-suggest-dataset publish --pin"):
        dataset_hub.download(tmp_path / "dataset", pin_file)

    assert snapshot_calls == []


def test_download_without_a_dataset_repo_says_what_to_add(tmp_path, pinned_file, snapshot_calls):
    hub.write_dataset_pin(hub.DatasetPin(repo_id=None, revision=COMMIT), pinned_file)

    with pytest.raises(hub.HubError, match="dataset_repo_id"):
        dataset_hub.download(tmp_path / "dataset", pinned_file)

    assert snapshot_calls == []


def test_download_without_a_token_says_how_to_log_in(tmp_path, pinned_file, snapshot_calls, token):
    token.value = None

    with pytest.raises(hub.HubError, match=r"privé.*HF_TOKEN.*hf auth login"):
        dataset_hub.download(tmp_path / "dataset", pinned_file)

    assert snapshot_calls == []


def test_download_with_a_pin_file_from_before_the_dataset_existed(tmp_path, snapshot_calls):
    old = tmp_path / "models.lock.json"
    old.write_text(json.dumps({"repo_id": "someone/models", "revision": WEIGHTS_REVISION}), encoding="utf-8")

    with pytest.raises(hub.HubError, match="dataset_repo_id"):
        dataset_hub.download(tmp_path / "dataset", old)


def test_download_reports_a_repo_it_cannot_see(tmp_path, pinned_file, monkeypatch):
    def not_found(**kwargs):
        raise hf_error(RepositoryNotFoundError, 404)

    monkeypatch.setattr(dataset_hub, "snapshot_download", not_found)

    with pytest.raises(hub.HubError, match=rf"{DATASET_REPO}.*accès"):
        dataset_hub.download(tmp_path / "dataset", pinned_file)


def test_download_reports_a_revision_that_does_not_exist(tmp_path, pinned_file, monkeypatch):
    def no_revision(**kwargs):
        raise hf_error(RevisionNotFoundError, 404)

    monkeypatch.setattr(dataset_hub, "snapshot_download", no_revision)

    with pytest.raises(hub.HubError, match=rf"{COMMIT}.*introuvable"):
        dataset_hub.download(tmp_path / "dataset", pinned_file)


def test_download_refuses_files_that_do_not_match_the_data_fingerprint(
    tmp_path, pinned_file, snapshot_calls, hub_dataset
):
    part = hub_dataset / prepare.PART_FILES["val"]
    part.write_bytes(part.read_bytes().replace(b"Title", b"Titel"))

    with pytest.raises(hub.HubError, match=r"téléchargé.*révision"):
        dataset_hub.download(tmp_path / "dataset", pinned_file)


def test_download_refuses_a_recent_test_that_does_not_match_the_data_fingerprint(
    tmp_path, pinned_file, snapshot_calls, hub_dataset
):
    part = hub_dataset / "test_recent.jsonl"
    part.write_bytes(part.read_bytes().replace(b"Title", b"Titel"))

    with pytest.raises(hub.HubError, match=r"téléchargé.*révision"):
        dataset_hub.download(tmp_path / "dataset", pinned_file)


# --- commande --------------------------------------------------------------------------------


@pytest.fixture
def recorded(monkeypatch):
    calls = []
    monkeypatch.setattr(
        dataset_hub,
        "publish",
        lambda directory, pin=False: calls.append(("publish", directory, pin)) or COMMIT,
    )
    monkeypatch.setattr(dataset_hub, "download", lambda dest: calls.append(("download", dest)) or dest)
    return calls


def test_publish_command_passes_its_options_and_prints_the_revision(tmp_path, recorded, capsys):
    dataset_hub.main(["publish", "--source", str(tmp_path), "--pin"])

    assert recorded == [("publish", tmp_path, True)]
    out = capsys.readouterr().out
    assert COMMIT in out
    assert "models.lock.json" in out


def test_publish_command_defaults_to_the_prepared_dataset_folder_without_pin(recorded, capsys):
    dataset_hub.main(["publish"])

    assert recorded == [("publish", dataset_hub.DATASET_DIR, False)]
    assert "--pin" in capsys.readouterr().out  # dit comment épingler


def test_download_command_passes_the_destination(tmp_path, recorded):
    dataset_hub.main(["download", "--dest", str(tmp_path)])

    assert recorded == [("download", tmp_path)]


def test_download_command_defaults_to_the_prepared_dataset_folder(recorded):
    dataset_hub.main(["download"])

    assert recorded == [("download", dataset_hub.DATASET_DIR)]


def test_a_hub_error_is_a_message_and_a_failing_exit_code(monkeypatch, capsys):
    def refuse(directory, pin=False):
        raise hub.HubError("le dataset est public")

    monkeypatch.setattr(dataset_hub, "publish", refuse)

    with pytest.raises(SystemExit) as exit_info:
        dataset_hub.main(["publish"])

    assert exit_info.value.code == 1
    assert "le dataset est public" in capsys.readouterr().err


def test_an_http_error_from_the_hub_is_a_message_and_a_failing_exit_code(monkeypatch, capsys):
    def forbidden(directory, pin=False):
        raise hf_error(HfHubHTTPError, 403)

    monkeypatch.setattr(dataset_hub, "publish", forbidden)

    with pytest.raises(SystemExit) as exit_info:
        dataset_hub.main(["publish"])

    assert exit_info.value.code == 1
    assert "403" in capsys.readouterr().err


def test_the_command_is_declared_in_pyproject():
    scripts = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]

    assert scripts["tag-suggest-dataset"] == "tag_suggest.dataset_hub:main"


# --- le code ne crée jamais le repo ------------------------------------------------------------


def test_no_source_file_can_create_a_hub_repo():
    """Le repo du dataset est créé à la main, en privé (ADR-0016) : aucune création, même implicite.

    `upload_large_folder` crée le repo s'il n'existe pas ; `upload_folder` ne le fait jamais.
    """
    forbidden = re.compile(r"create_repo|upload_large_folder|duplicate_repo|\bcreate_commit\b")

    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in (REPO_ROOT / "tag_suggest").rglob("*.py")
        if forbidden.search(path.read_text(encoding="utf-8"))
    ]

    assert offenders == []
