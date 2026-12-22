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
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fake_stackexchange import FakeStackExchange
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.utils import filter_repo_objects
from retrain_support import keep_temporary_folders

from tag_suggest import dataset_hub, hub, paths, prepare
from tag_suggest.cli import collect
from tag_suggest.paths import REPO_ROOT

WEIGHTS_REVISION = "0123456789abcdef0123456789abcdef01234567"
COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
OTHER_COMMIT = "11112222333344445555666677778888aaaabbbb"  # une autre révision que celle qui est épinglée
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
        posts, historical_test_ids=[1, 2, 3], recent_test_ids=[18, 19], min_tag_examples=1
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
    for name in [*prepare.PART_FILES.values(), prepare.MANIFEST_FILE]:
        assert any(fnmatch.fnmatch(name, pattern) for pattern in deleted), name
    # ... mais rien d'autre : ni la fiche, ni l'état de la collecte, ni le fichier de l'enseignant
    # (`*` traverse les `/` : un motif comme `*.jsonl` les effacerait).
    for name in ["README.md", ".gitattributes", "state/pages.jsonl", "teacher/questions.csv"]:
        assert not any(fnmatch.fnmatch(name, pattern) for pattern in deleted), name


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


def test_download_can_fetch_another_revision_than_the_pinned_one(tmp_path, pinned_file, snapshot_calls):
    before = pinned_file.read_bytes()

    dataset_hub.download(tmp_path / "dataset", pinned_file, OTHER_COMMIT)

    assert [call["revision"] for call in snapshot_calls] == [OTHER_COMMIT]
    assert pinned_file.read_bytes() == before


def test_download_of_a_given_revision_needs_no_pinned_one(tmp_path, pin_file, snapshot_calls):
    dataset_hub.download(tmp_path / "dataset", pin_file, OTHER_COMMIT)

    assert [call["revision"] for call in snapshot_calls] == [OTHER_COMMIT]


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

    with pytest.raises(hub.HubError, match=rf"{COMMIT}.*introuvable.*dataset_revision dans models.lock.json"):
        dataset_hub.download(tmp_path / "dataset", pinned_file)


def test_download_reports_an_unreachable_hub(tmp_path, pinned_file, monkeypatch):
    def offline(**kwargs):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr(dataset_hub, "snapshot_download", offline)

    with pytest.raises(hub.HubError, match="injoignable"):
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


# --- la révision du Hub contient-elle ces données ? ----------------------------------------------


def test_a_published_dataset_is_recognized_by_its_fingerprint(dataset_dir, pinned_file, repo):
    dataset_hub.publish(dataset_dir, pinned_file)

    dataset_hub.require_published(prepare.read_dataset(dataset_dir).revision, OTHER_COMMIT, pinned_file)

    (download,) = repo.downloads
    assert download == {"revision": OTHER_COMMIT, "files": ["dataset.json"]}  # pas les titres


def test_a_revision_that_holds_other_data_is_refused(dataset_dir, pinned_file, repo):
    dataset_hub.publish(dataset_dir, pinned_file)
    published = prepare.read_dataset(dataset_dir).revision

    with pytest.raises(hub.HubError) as error:
        dataset_hub.require_published("sha256:local", OTHER_COMMIT, pinned_file)

    for text in (OTHER_COMMIT, published, "sha256:local", "tag-suggest-dataset publish"):
        assert text in str(error.value)


@pytest.mark.parametrize("manifest", [None, b"{", b"[]", b"{}"])
def test_a_revision_without_a_prepared_dataset_is_refused(pinned_file, repo, manifest):
    repo.files["state/pages.jsonl"] = page(1)  # par exemple le commit d'un `publish-state`
    if manifest is not None:
        repo.files["dataset.json"] = manifest

    with pytest.raises(hub.HubError, match="ne contient pas de dataset préparé"):
        dataset_hub.require_published("sha256:local", OTHER_COMMIT, pinned_file)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (hf_error(RevisionNotFoundError, 404), rf"{OTHER_COMMIT}.*introuvable"),
        (hf_error(RepositoryNotFoundError, 404), "accès"),
        (LocalEntryNotFoundError("offline"), "injoignable"),
    ],
)
def test_a_revision_that_cannot_be_read_is_not_taken_for_good(pinned_file, monkeypatch, error, message):
    def failing(**kwargs):
        raise error

    monkeypatch.setattr(dataset_hub, "snapshot_download", failing)

    with pytest.raises(hub.HubError, match=message):
        dataset_hub.require_published("sha256:local", OTHER_COMMIT, pinned_file)


def test_verifying_a_revision_needs_a_token(pinned_file, repo, token):
    token.value = None

    with pytest.raises(hub.HubError, match=r"vérification.*HF_TOKEN"):
        dataset_hub.require_published("sha256:local", OTHER_COMMIT, pinned_file)

    assert repo.downloads == []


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


# --- un repo qui garde ses fichiers : la collecte et le dataset côte à côte --------------------


class FakeRepo:
    """Un repo dataset en mémoire, avec les règles de motifs du Hub (`filter_repo_objects`)."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.commits: list[str] = []
        self.downloads: list[dict] = []

    def upload_folder(
        self,
        *,
        repo_id,
        folder_path,
        repo_type,
        token,
        commit_message,
        allow_patterns=None,
        ignore_patterns=None,
        delete_patterns=None,
    ):
        assert (repo_id, repo_type, token) == (DATASET_REPO, "dataset", TOKEN)
        folder = Path(folder_path)
        local = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
        kept = filter_repo_objects(local, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns)
        added = {name: local[name].read_bytes() for name in kept}
        if delete_patterns:
            for name in list(filter_repo_objects(self.files, allow_patterns=delete_patterns)):
                if name != ".gitattributes" and name not in added:
                    del self.files[name]
        self.files.update(added)
        self.commits.append(commit_message)
        return SimpleNamespace(oid=f"commit-{len(self.commits)}")

    def snapshot_download(
        self,
        *,
        repo_id,
        repo_type,
        local_dir,
        token,
        revision=None,
        allow_patterns=None,
        ignore_patterns=None,
    ):
        assert (repo_id, repo_type, token) == (DATASET_REPO, "dataset", TOKEN)
        names = list(
            filter_repo_objects(self.files, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns)
        )
        self.downloads.append({"revision": revision, "files": names})
        for name in names:
            path = Path(local_dir) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.files[name])
        return str(local_dir)


@pytest.fixture
def repo(monkeypatch, repo_info):
    fake = FakeRepo()
    monkeypatch.setattr(dataset_hub, "upload_folder", fake.upload_folder)
    monkeypatch.setattr(dataset_hub, "snapshot_download", fake.snapshot_download)
    return fake


def page(number):
    """Une ligne du cache de collecte : une requête faite et son post."""
    post = {"post_id": number, "date": "2026-01-01T00:00:00Z", "title": f"T{number}", "tags": ["python"]}
    return (json.dumps({"request": f"y2020:{number}", "posts": [post]}) + "\n").encode()


class Machine:
    """Les chemins par défaut de `collect` et `prepare`, sur une machine donnée."""

    def __init__(self, root):
        self.cache = root / "data" / "stackexchange"
        self.pages = self.cache / "pages.jsonl"
        self.state = self.cache / "state.json"
        self.recent = root / "data" / "recent_test_all_tags.jsonl"
        self.teacher = root / "data-prof" / "stackoverflow_questions.csv"

    def fill(self, pages=(1, 2), recent=True, teacher=True, marker=None):
        self.cache.mkdir(parents=True, exist_ok=True)
        self.pages.write_bytes(b"".join(page(n) for n in pages))
        self.state.write_bytes(b'{"anchor": "2026-01-01T00:00:00+00:00", "backoff_until": null}\n')
        if marker:
            self.set_marker(marker)
        if recent:
            self.recent.write_bytes(b'{"post_id": 7, "date": null, "title": "R", "tags": []}\n')
        if teacher:
            self.teacher.parent.mkdir(parents=True, exist_ok=True)
            self.teacher.write_bytes(b"title;tags\nfake;python\n")
        return self

    def set_marker(self, moment, backoff_until=None):
        """Le repère « collecté jusqu'à » de `state.json` (l'instant de départ est le 2026-01-01)."""
        state = {"anchor": "2026-01-01T00:00:00+00:00", "backoff_until": backoff_until}
        if moment is not None:
            state["collected_until"] = moment
        self.state.write_bytes((json.dumps(state) + "\n").encode())

    def publish(self, pin_file, **options):
        options.setdefault("teacher_csv", self.teacher if self.teacher.exists() else None)
        return dataset_hub.publish_state(self.cache, self.recent, pin_path=pin_file, **options)

    def download(self, pin_file, **options):
        return dataset_hub.download_state(self.cache, self.recent, self.teacher, pin_file, **options)

    def snapshot(self):
        files = [self.pages, self.state, self.recent, self.teacher]
        return [path.read_bytes() if path.exists() else None for path in files]


@pytest.fixture(autouse=True)
def no_default_teacher_file(tmp_path, monkeypatch):
    """Aucun test ne lit le vrai fichier de l'enseignant de la machine."""
    monkeypatch.setattr(dataset_hub, "TEACHER_CSV", tmp_path / "no-data-prof" / "questions.csv")


@pytest.fixture
def old_machine(tmp_path):
    return Machine(tmp_path / "old").fill()


@pytest.fixture
def new_machine(tmp_path):
    return Machine(tmp_path / "new")


STATE_NAMES = {"state/pages.jsonl", "state/state.json", "state/recent_test_all_tags.jsonl"}
TEACHER_NAME = "teacher/stackoverflow_questions.csv"


def test_publishing_the_dataset_touches_nothing_but_its_own_files(dataset_dir, pin_file, repo):
    others = {name: b"keep me" for name in [*STATE_NAMES, TEACHER_NAME, "README.md", "notes/a.jsonl"]}
    repo.files.update(others)
    # Des restes dans le dossier local ne doivent pas remplacer ceux du Hub.
    for name in ["state/pages.jsonl", "teacher/stackoverflow_questions.csv", "README.md"]:
        (dataset_dir / name).parent.mkdir(exist_ok=True)
        (dataset_dir / name).write_bytes(b"stale local copy")

    dataset_hub.publish(dataset_dir, pin_file)

    assert {name: repo.files[name] for name in others} == others
    assert set(repo.files) == {*others, *prepare.PART_FILES.values(), prepare.MANIFEST_FILE}


def test_downloading_the_dataset_fetches_neither_the_state_nor_the_teacher_file(
    dataset_dir, tmp_path, pinned_file, repo
):
    dataset_hub.publish(dataset_dir, pinned_file)
    repo.files.update({name: b"x" for name in [*STATE_NAMES, TEACHER_NAME]})

    dest = dataset_hub.download(tmp_path / "fresh", pinned_file)

    assert not (dest / "state").exists()
    assert not (dest / "teacher").exists()
    assert prepare.read_dataset(dest).revision == prepare.read_dataset(dataset_dir).revision


# --- état de la collecte : publication ---------------------------------------------------------


def test_publish_state_sends_the_state_and_the_teacher_file_in_one_commit(old_machine, pin_file, repo):
    repo.files.update({"train.jsonl": b"dataset", "dataset.json": b"{}", "README.md": b"card"})
    before = pin_file.read_bytes()

    publication = old_machine.publish(pin_file)

    assert publication.revision == "commit-1"
    assert len(repo.commits) == 1
    assert set(publication.files) == {*STATE_NAMES, TEACHER_NAME}
    assert set(repo.files) == {"train.jsonl", "dataset.json", "README.md", *STATE_NAMES, TEACHER_NAME}
    assert repo.files["state/pages.jsonl"] == old_machine.pages.read_bytes()
    assert repo.files["state/state.json"] == old_machine.state.read_bytes()
    assert repo.files["state/recent_test_all_tags.jsonl"] == old_machine.recent.read_bytes()
    assert repo.files[TEACHER_NAME] == old_machine.teacher.read_bytes()
    assert pin_file.read_bytes() == before  # rien d'épinglé : la CI et le déploiement ne voient rien


def test_a_folder_left_behind_after_the_commit_does_not_hide_the_state_publication(
    old_machine, pin_file, repo, tmp_path, monkeypatch
):
    keep_temporary_folders(monkeypatch, tmp_path / "temporary", "tag-suggest-state-")
    (tmp_path / "temporary").mkdir()

    publication = old_machine.publish(pin_file, force=True)  # sans comparaison : seul le dossier du commit

    assert publication.revision == "commit-1"
    assert list((tmp_path / "temporary").glob("tag-suggest-state-*"))  # le dossier est resté là


@pytest.mark.parametrize("missing", ["teacher", "recent"])
def test_publish_state_keeps_on_the_hub_an_optional_file_that_is_missing_here(
    tmp_path, pin_file, repo, missing
):
    name = TEACHER_NAME if missing == "teacher" else "state/recent_test_all_tags.jsonl"
    repo.files[name] = f"old {missing}".encode()
    machine = Machine(tmp_path / "m").fill(**{missing: False})

    machine.publish(pin_file)

    assert repo.files[name] == f"old {missing}".encode()


def test_publish_state_takes_the_teacher_file_at_its_default_path(tmp_path, pin_file, repo, monkeypatch):
    machine = Machine(tmp_path / "m").fill()
    monkeypatch.setattr(dataset_hub, "TEACHER_CSV", machine.teacher)

    dataset_hub.publish_state(machine.cache, machine.recent, pin_path=pin_file)

    assert repo.files[TEACHER_NAME] == machine.teacher.read_bytes()


def test_publish_state_refuses_a_teacher_file_that_was_asked_for_and_is_missing(tmp_path, pin_file, repo):
    machine = Machine(tmp_path / "m").fill(teacher=False)

    with pytest.raises(hub.HubError, match="introuvable"):
        machine.publish(pin_file, teacher_csv=machine.teacher)

    assert repo.commits == []


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m.pages.unlink(),
        lambda m: m.state.unlink(),
        lambda m: m.pages.write_bytes(b"not json\n" + page(1)),
        lambda m: m.state.write_bytes(b"{"),
        lambda m: m.recent.write_bytes(b"{\n"),
    ],
    ids=["no-pages", "no-state", "damaged-pages", "damaged-state", "damaged-recent-test"],
)
def test_publish_state_refuses_a_missing_or_damaged_state(old_machine, pin_file, repo, damage):
    damage(old_machine)

    with pytest.raises(hub.HubError, match="rien n'est publié"):
        old_machine.publish(pin_file)

    assert repo.commits == []


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (SimpleNamespace(private=False), "public"),
        (SimpleNamespace(private=None), "privé"),
        (hf_error(RepositoryNotFoundError, 404), "introuvable.*à la main"),
    ],
    ids=["public", "unknown", "missing"],
)
def test_publish_state_only_writes_to_an_existing_private_repo(
    old_machine, pin_file, repo, repo_info, answer, message
):
    repo_info.answer = answer

    with pytest.raises(hub.HubError, match=message):
        old_machine.publish(pin_file)

    assert repo.commits == []


def test_publish_state_needs_a_token(old_machine, pin_file, repo, repo_info, token):
    token.value = None

    with pytest.raises(hub.HubError, match=r"HF_TOKEN.*hf auth login"):
        old_machine.publish(pin_file)

    assert repo_info.calls == []
    assert repo.commits == []


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda m: m.pages.write_bytes(page(1)), "pages.jsonl"),
        (
            lambda m: m.recent.write_bytes(b'{"post_id": 8, "date": null, "title": "Other", "tags": []}\n'),
            "recent_test_all_tags.jsonl",
        ),
        (lambda m: m.teacher.write_bytes(b"older\n"), "stackoverflow_questions.csv"),
    ],
    ids=["fewer-requests", "other-recent-test", "other-teacher-file"],
)
def test_publish_state_refuses_to_replace_a_hub_state_that_holds_more_unless_forced(
    tmp_path, old_machine, pin_file, repo, change, named
):
    old_machine.publish(pin_file)
    on_hub = dict(repo.files)
    stale = Machine(tmp_path / "stale").fill()
    change(stale)

    with pytest.raises(hub.HubError, match=rf"{named}.*--force"):
        stale.publish(pin_file)

    assert repo.files == on_hub
    assert len(repo.commits) == 1  # celui de la première publication

    stale.publish(pin_file, force=True)
    assert repo.files["state/pages.jsonl"] == stale.pages.read_bytes()
    assert len(repo.commits) == 2


def test_publish_state_sends_without_question_a_local_state_that_is_ahead_or_equal(
    tmp_path, old_machine, pin_file, repo
):
    old_machine.publish(pin_file)
    old_machine.publish(pin_file)  # identique au Hub
    ahead = Machine(tmp_path / "ahead").fill(pages=(1, 2, 3))
    ahead.pages.write_bytes(ahead.pages.read_bytes() + b'{"request": "cut')  # écriture coupée

    ahead.publish(pin_file)

    assert repo.files["state/pages.jsonl"] == ahead.pages.read_bytes()
    assert len(repo.commits) == 3


def test_publish_state_does_not_compare_optional_files_it_does_not_send(
    tmp_path, old_machine, pin_file, repo
):
    old_machine.publish(pin_file)
    bare = Machine(tmp_path / "bare").fill(recent=False, teacher=False)

    bare.publish(pin_file)

    assert repo.files[TEACHER_NAME] == old_machine.teacher.read_bytes()
    assert repo.files["state/recent_test_all_tags.jsonl"] == old_machine.recent.read_bytes()


def test_publish_state_refuses_to_replace_a_hub_state_whose_marker_is_further_even_with_the_same_pages(
    tmp_path, pin_file, repo
):
    Machine(tmp_path / "hub").fill(marker="2026-03-10T00:00:00+00:00").publish(pin_file)
    on_hub = dict(repo.files)
    behind = Machine(tmp_path / "behind").fill(marker="2026-02-01T00:00:00+00:00")

    with pytest.raises(hub.HubError, match=r"state\.json.*--force"):
        behind.publish(pin_file)

    assert repo.files == on_hub
    behind.publish(pin_file, force=True)
    assert repo.files["state/state.json"] == behind.state.read_bytes()


def test_publish_state_treats_a_missing_marker_as_the_starting_moment(tmp_path, pin_file, repo):
    Machine(tmp_path / "hub").fill().publish(pin_file)  # un état d'avant le mode incrémental
    ahead = Machine(tmp_path / "ahead").fill(marker="2026-02-01T00:00:00+00:00")

    ahead.publish(pin_file)  # en avance sur le Hub : part sans question

    assert repo.files["state/state.json"] == ahead.state.read_bytes()
    old = Machine(tmp_path / "old").fill()
    with pytest.raises(hub.HubError, match=r"state\.json.*--force"):
        old.publish(pin_file)  # l'ancien format est en retard sur le Hub : il ne l'écrase pas


def test_publish_state_ignores_the_backoff_and_an_equal_marker(tmp_path, pin_file, repo):
    Machine(tmp_path / "hub").fill(marker="2026-03-10T00:00:00+00:00").publish(pin_file)
    same = Machine(tmp_path / "same").fill(marker="2026-03-10T00:00:00+00:00")
    same.set_marker("2026-03-10T00:00:00+00:00", backoff_until=1234.5)

    same.publish(pin_file)

    assert repo.files["state/state.json"] == same.state.read_bytes()


def test_publish_state_checks_the_marker_of_the_local_state_before_sending(old_machine, pin_file, repo):
    old_machine.set_marker("not a date")

    with pytest.raises(hub.HubError, match="rien n'est publié"):
        old_machine.publish(pin_file)

    assert repo.commits == []


# --- état de la collecte : téléchargement ------------------------------------------------------


def test_download_state_restores_a_new_machine_from_the_latest_revision(
    old_machine, new_machine, pin_file, repo
):
    old_machine.publish(pin_file)
    repo.files["train.jsonl"] = b"dataset"
    repo.downloads.clear()
    hub.write_dataset_pin(hub.DatasetPin(DATASET_REPO, COMMIT), pin_file)  # une vieille révision

    written = new_machine.download(pin_file)

    assert new_machine.snapshot() == old_machine.snapshot()
    assert set(written) == {new_machine.pages, new_machine.state, new_machine.recent, new_machine.teacher}
    assert [call["revision"] for call in repo.downloads] == [None]  # la dernière, pas celle qui est épinglée
    assert not (new_machine.cache / "train.jsonl").exists()


def test_download_state_updates_a_local_state_that_is_only_behind(tmp_path, old_machine, pin_file, repo):
    old_machine.publish(pin_file)
    behind = Machine(tmp_path / "behind").fill(pages=(1,), recent=False, teacher=False)
    behind.pages.write_bytes(behind.pages.read_bytes() + b'{"request": "cut')  # écriture coupée

    behind.download(pin_file)

    assert behind.snapshot() == old_machine.snapshot()


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda m: m.pages.write_bytes(page(1) + page(2) + page(3)), "pages.jsonl"),
        (lambda m: m.recent.write_bytes(b"another draw\n"), "recent_test_all_tags.jsonl"),
        (lambda m: m.teacher.write_bytes(b"newer\n"), "stackoverflow_questions.csv"),
    ],
    ids=["more-requests", "other-recent-test", "other-teacher-file"],
)
def test_download_state_overwrites_a_local_state_the_hub_lacks_only_when_forced(
    tmp_path, old_machine, pin_file, repo, change, named
):
    old_machine.publish(pin_file)
    local = Machine(tmp_path / "local").fill(pages=(1,))
    change(local)
    before = local.snapshot()

    with pytest.raises(hub.HubError, match=rf"{named}.*--force"):
        local.download(pin_file)

    assert local.snapshot() == before  # rien n'est écrit, pas même les fichiers sans conflit

    local.download(pin_file, force=True)
    assert local.snapshot() == old_machine.snapshot()


def test_download_state_does_not_overwrite_a_local_marker_that_is_further_than_the_hubs(
    tmp_path, pin_file, repo
):
    Machine(tmp_path / "hub").fill(marker="2026-02-01T00:00:00+00:00").publish(pin_file)
    local = Machine(tmp_path / "local").fill(marker="2026-03-10T00:00:00+00:00")  # mêmes requêtes
    before = local.snapshot()

    with pytest.raises(hub.HubError, match=r"state\.json.*--force"):
        local.download(pin_file)

    assert local.snapshot() == before
    local.download(pin_file, force=True)
    assert local.state.read_bytes() == repo.files["state/state.json"]


def test_download_state_updates_a_local_marker_that_is_behind_or_missing(tmp_path, pin_file, repo):
    Machine(tmp_path / "hub").fill(marker="2026-03-10T00:00:00+00:00").publish(pin_file)
    for number, marker in enumerate((None, "2026-02-01T00:00:00+00:00", "2026-03-10T00:00:00+00:00")):
        local = Machine(tmp_path / f"local-{number}").fill(marker=marker)

        local.download(pin_file)

        assert local.state.read_bytes() == repo.files["state/state.json"]


def test_download_state_compares_a_local_marker_with_the_starting_moment_of_an_old_hub_state(
    tmp_path, pin_file, repo
):
    Machine(tmp_path / "hub").fill().publish(pin_file)  # sans repère : l'instant de départ
    local = Machine(tmp_path / "local").fill(marker="2026-01-05T00:00:00+00:00")

    with pytest.raises(hub.HubError, match=r"state\.json.*--force"):
        local.download(pin_file)


def test_download_state_keeps_local_files_the_hub_does_not_have(tmp_path, pin_file, repo):
    Machine(tmp_path / "old").fill(recent=False, teacher=False).publish(pin_file)
    local = Machine(tmp_path / "local").fill(pages=(1,))
    recent, teacher = local.recent.read_bytes(), local.teacher.read_bytes()

    local.download(pin_file)

    assert (local.recent.read_bytes(), local.teacher.read_bytes()) == (recent, teacher)


def test_download_state_without_any_state_on_the_hub_says_to_publish_it(new_machine, pin_file, repo):
    repo.files["train.jsonl"] = b"dataset"

    with pytest.raises(hub.HubError, match="publish-state"):
        new_machine.download(pin_file)

    assert new_machine.snapshot() == [None] * 4


def test_download_state_needs_a_token(new_machine, pin_file, repo, token):
    token.value = None

    with pytest.raises(hub.HubError, match=r"HF_TOKEN.*hf auth login"):
        new_machine.download(pin_file)

    assert repo.downloads == []


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (hf_error(RepositoryNotFoundError, 404), "introuvable"),
        (LocalEntryNotFoundError("offline"), "injoignable"),
    ],
    ids=["repo", "offline"],
)
def test_download_state_reports_what_it_cannot_reach(new_machine, pin_file, monkeypatch, error, message):
    def fail(**kwargs):
        raise error

    monkeypatch.setattr(dataset_hub, "snapshot_download", fail)

    with pytest.raises(hub.HubError, match=message):
        new_machine.download(pin_file)


def test_a_collection_resumes_on_a_new_machine_without_redoing_any_request(
    tmp_path, new_machine, pin_file, repo, monkeypatch, capsys
):
    monkeypatch.delenv("STACKEXCHANGE_KEY", raising=False)
    first, second = FakeStackExchange(), FakeStackExchange()
    old = Machine(tmp_path / "old")
    arguments = ["--target", "200", "--recent-size", "50"]

    def run(machine, api):
        collect.main(
            [*arguments, "--cache-dir", str(machine.cache), "--recent-test", str(machine.recent)],
            transport=api.transport,
            sleep=lambda seconds: None,
        )

    run(old, first)
    old.publish(pin_file)
    new_machine.download(pin_file)
    run(new_machine, second)

    assert first.calls and second.calls == []
    assert new_machine.recent.read_bytes() == old.recent.read_bytes()


# --- état de la collecte : commande ------------------------------------------------------------


@pytest.fixture
def recorded_state(monkeypatch):
    calls = []
    publication = dataset_hub.StatePublication(COMMIT, ["state/pages.jsonl"])
    monkeypatch.setattr(
        dataset_hub,
        "publish_state",
        lambda cache, recent, teacher_csv=None, force=False: (
            calls.append(("publish", cache, recent, teacher_csv, force)) or publication
        ),
    )
    monkeypatch.setattr(
        dataset_hub,
        "download_state",
        lambda cache, recent, teacher, force=False: (
            calls.append(("download", cache, recent, teacher, force)) or [cache / "pages.jsonl"]
        ),
    )
    return calls


def test_state_commands_default_to_the_paths_of_collect_and_prepare(recorded_state, capsys):
    dataset_hub.main(["publish-state"])
    dataset_hub.main(["download-state"])

    assert recorded_state == [
        ("publish", paths.STACKEXCHANGE_DIR, paths.RECENT_TEST_FILE, None, False),
        ("download", paths.STACKEXCHANGE_DIR, paths.RECENT_TEST_FILE, dataset_hub.TEACHER_CSV, False),
    ]
    out = capsys.readouterr().out
    assert COMMIT in out
    assert "conservé" in out  # pas de fichier de l'enseignant : celui du Hub reste


def test_state_commands_pass_their_options(tmp_path, recorded_state):
    options = ["--cache-dir", "c", "--recent-test", "r", "--teacher-csv", "t"]

    dataset_hub.main(["publish-state", *options, "--force"])
    dataset_hub.main(["download-state", *options, "--force"])

    assert recorded_state == [
        ("publish", Path("c"), Path("r"), Path("t"), True),
        ("download", Path("c"), Path("r"), Path("t"), True),
    ]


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
