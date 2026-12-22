"""Ce qu'il faut pour lancer `tag-suggest-retrain` sur de petites données, dans un dossier temporaire.

Le seam est le point d'entrée de la commande (`tag_suggest.cli.retrain.main`). Autour de lui, quatre
frontières sont remplacées ou isolées, et rien ne sort de `tmp_path` :

- le **Hub** : `HubFake` est un repo de poids qui garde ses révisions successives (`snapshot_download`
  sert une révision, `upload_folder` en crée une, avec la même sémantique que la vraie fonction pour
  `path_in_repo` et `delete_patterns`) ;
- le **repo privé du dataset**, en lecture seule : `DatasetHubFake` ;
- **`gh`** : `GhFake` remplace l'appel du sous-processus, et note ce qu'on lui demande ;
- **Git** : le vrai `git`, dans un dépôt créé par le test (`GitRepo`) avec un dépôt « distant » nu à côté,
  sans la configuration Git de la machine (ni hook, ni signature, ni identité).

Ces classes ne sont pas des tests : les fixtures qui les fournissent sont dans `conftest.py`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from huggingface_hub.utils import filter_repo_objects
from tiny_bert import save_tiny_distilbert

from tag_suggest import prepare
from tag_suggest.cli import retrain as retrain_cli
from tag_suggest.cli import train as train_cli
from tag_suggest.models.classic import ClassicSuggester

VOCABULARY = ["python", "java", "c#", "go", "ruby", "rust"]
PHRASES = {
    "python": "how to sort a python list",
    "java": "java stream filter example",
    "c#": "c# linq group by query",
    "go": "go goroutine channel select",
    "ruby": "ruby block yield proc",
    "rust": "rust borrow checker lifetime",
}
WEIGHTS_REVISION = "0123456789abcdef0123456789abcdef01234567"
DATASET_REVISION = "fedcba9876543210fedcba9876543210fedcba98"
NEW_DATASET_REVISION = "11112222333344445555666677778888aaaabbbb"  # publiée, pas encore épinglée
WEIGHTS_REPO = "someone/models"
RECENT_DATE = "2026-03-01T00:00:00+00:00"  # la date de chaque post récent de `make_posts`
PULL_REQUEST_URL = "https://github.com/someone/project/pull/7"


def title(tag: str, i: int) -> str:
    return f"{PHRASES[tag]} number {i}"


def make_posts() -> tuple[pd.DataFrame, list[int], list[int]]:
    """20 posts par tag (les 3 premiers forment le test historique) et 2 posts récents par tag."""
    rows, historical, recent = [], [], []
    for t, tag in enumerate(VOCABULARY):
        for i in range(20):
            post_id = 1 + 20 * t + i
            rows.append((post_id, None, title(tag, i), [tag], "lab1"))
            if i < 3:
                historical.append(post_id)
        for i in range(2):
            post_id = 1001 + 2 * t + i
            rows.append((post_id, RECENT_DATE, title(tag, 100 + i), [tag], "api"))
            recent.append(post_id)
    return pd.DataFrame(rows, columns=prepare.COLUMNS), historical, recent


def write_lock(path: Path, revision=WEIGHTS_REVISION, dataset_revision=DATASET_REVISION) -> Path:
    content = {
        "repo_id": WEIGHTS_REPO,
        "revision": revision,
        "dataset_repo_id": "someone/data",
        "dataset_revision": dataset_revision,
    }
    path.write_bytes((json.dumps(content, indent=2) + "\n").encode("utf-8"))  # LF sur toutes les plateformes
    return path


def publish_weak_classic(hub_fake, dataset) -> None:
    """Un modèle classique publié qui apprend les mauvais tags (chaque tag est décalé d'un cran)."""
    next_tag = {tag: VOCABULARY[(i + 1) % len(VOCABULARY)] for i, tag in enumerate(VOCABULARY)}
    shifted = [[next_tag[tags[0]]] for tags in dataset.train["tags"]]
    ClassicSuggester(VOCABULARY, C_grid=(1,)).fit(
        dataset.train["title"].tolist(), shifted, dataset.val["title"].tolist(), dataset.val["tags"].tolist()
    ).save(hub_fake.published / "classic", data_revision="sha256:old-data")


def publish_classic_that_knows(hub_fake, tags: list[str]) -> None:
    """Un modèle classique publié qui ne connaît que `tags` (et les a bien appris)."""
    titles = [f"{PHRASES.get(tag, tag)} number {i}" for tag in tags for i in range(10)]
    labels = [[tag] for tag in tags for _ in range(10)]
    suggester = ClassicSuggester(tags, C_grid=(1,)).fit(titles, labels, titles, labels)
    suggester.save(hub_fake.published / "classic")


def publish_same_classic(hub_fake, tmp_path: Path, dataset) -> None:
    """Un modèle classique publié entraîné comme le nouveau : exactement les mêmes métriques."""
    train_cli.main(
        [
            "--model", "classic",
            "--dataset", str(tmp_path / "dataset"),
            "--output", str(hub_fake.published / "classic"),
        ]
    )  # fmt: skip


def save_quick_distilbert(directory: Path) -> None:
    """Un DistilBERT minuscule qui apprend les titres d'ici en quelques epochs.

    Celui de `tiny_bert.py`, avec des poids de départ plus grands : ceux de DistilBERT sont faits pour des
    couches de 768 valeurs, et une si petite couche n'en apprendrait presque rien.
    """
    import torch
    from transformers import DistilBertConfig, DistilBertForMaskedLM

    save_tiny_distilbert(directory)
    torch.manual_seed(0)
    config = DistilBertConfig.from_pretrained(directory, initializer_range=0.25)
    DistilBertForMaskedLM(config).save_pretrained(directory)


def tree_of(directory: Path) -> dict[str, bytes]:
    """Les fichiers d'un dossier : chemin relatif (avec `/`) -> octets."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


# --- le Hub ------------------------------------------------------------------------------------


class HubFake:
    """Le repo des poids : des révisions successives, chacune une arborescence de fichiers.

    Ce que le test dépose dans `published` (un dossier par modèle) est la révision épinglée au départ,
    `WEIGHTS_REVISION`. `upload_folder` crée une nouvelle révision à partir de la dernière : les fichiers
    qu'on n'y touche pas restent, comme sur le vrai Hub.
    """

    def __init__(self, directory: Path):
        self.published = directory
        self.published.mkdir(parents=True)
        self.commits: dict[str, dict[str, bytes]] = {}
        self.head: str | None = None
        self.downloads: list[dict] = []
        self.uploads: list[dict] = []
        self.failure: Exception | None = None  # levée par la prochaine publication
        self.auth_checks: list[dict] = []
        self.write_denied: Exception | None = None  # levée par la vérification du droit d'écriture

    def _ensure_initial(self) -> None:
        if not self.commits:
            self.commits[WEIGHTS_REVISION] = tree_of(self.published)
            self.head = WEIGHTS_REVISION

    @property
    def tree(self) -> dict[str, bytes]:
        """Les fichiers de la dernière révision."""
        self._ensure_initial()
        return self.commits[self.head]

    def snapshot_download(self, **kwargs):
        self._ensure_initial()
        self.downloads.append(kwargs)
        tree = self.commits[kwargs["revision"]]  # une révision inconnue du Hub fait échouer le test
        for path, content in tree.items():
            if any(fnmatch.fnmatch(path, pattern) for pattern in kwargs["allow_patterns"]):
                target = Path(kwargs["local_dir"]) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        return kwargs["local_dir"]

    def auth_check(self, repo_id, **kwargs):
        self.auth_checks.append({"repo_id": repo_id, **kwargs})
        if self.write_denied is not None:
            raise self.write_denied

    def upload_folder(self, **kwargs):
        self._ensure_initial()
        if self.failure is not None:
            raise self.failure
        path_in_repo = (kwargs.get("path_in_repo") or "").strip("/")
        prefix = f"{path_in_repo}/" if path_in_repo else ""
        folder = Path(kwargs["folder_path"])
        added = {prefix + path: content for path, content in tree_of(folder).items()}
        # `delete_patterns` s'applique aux chemins relatifs à `path_in_repo`, `.gitattributes` est gardé.
        patterns = kwargs.get("delete_patterns") or []
        patterns = [patterns] if isinstance(patterns, str) else patterns
        deleted = [
            path
            for path in self.tree
            if path.startswith(prefix)
            and path != ".gitattributes"
            and path not in added  # la vraie fonction ne supprime pas ce qu'elle renvoie
            and any(fnmatch.fnmatch(path[len(prefix) :], pattern) for pattern in patterns)
        ]
        tree = {path: content for path, content in self.tree.items() if path not in deleted}
        tree.update(added)
        # Une révision distincte à chaque commit, et toujours la même pour la même suite de commits.
        revision = hashlib.sha1(f"commit {len(self.commits)} {self.head}".encode()).hexdigest()
        self.commits[revision] = tree
        self.head = revision
        self.uploads.append(
            {**kwargs, "deleted": sorted(deleted), "added": sorted(added), "revision": revision}
        )
        return SimpleNamespace(oid=revision)


class DatasetHubFake:
    """Le repo privé du dataset : pour chaque révision du Hub, les fichiers qu'elle contient."""

    def __init__(self):
        self.commits: dict[str, dict[str, bytes]] = {}
        self.downloads: list[dict] = []
        self.token: str | None = "hf_not_a_real_token"

    def publish(self, directory: Path, revision: str) -> None:
        self.commits[revision] = tree_of(directory)

    def snapshot_download(self, **kwargs):
        assert (kwargs["repo_id"], kwargs["repo_type"]) == ("someone/data", "dataset")
        assert kwargs["token"] == self.token  # privé
        self.downloads.append(kwargs)
        files = self.commits[kwargs["revision"]]  # une révision inconnue du Hub fait échouer le test
        patterns = {key: kwargs.get(key) for key in ("allow_patterns", "ignore_patterns")}
        for name in filter_repo_objects(files, **patterns):
            target = Path(kwargs["local_dir"]) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(files[name])
        return kwargs["local_dir"]


def keep_temporary_folders(monkeypatch, tmp_path: Path, prefix: str) -> None:
    """Les dossiers temporaires `prefix*` ne s'effacent pas, comme sous Windows quand un fichier y est encore
    ouvert ; ils sont créés dans `tmp_path`."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    remove = os.rmdir

    def rmdir(path, *args, **kwargs):
        if os.path.basename(os.fspath(path)).startswith(prefix):
            raise PermissionError(13, "fichier encore ouvert", os.fspath(path))
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", rmdir)


# --- gh ---------------------------------------------------------------------------------------


class GhFake:
    """Le sous-processus `gh` remplacé : note chaque appel, répond une URL de PR."""

    def __init__(self):
        self.calls: list[dict] = []
        self.failures: dict[str, Exception] = {}  # "pr", "repo" ou "--version" -> erreur à lever

    def run(self, args, *, cwd, stdin=None):
        self.calls.append({"args": list(args), "cwd": Path(cwd), "stdin": stdin})
        key = args[0]
        if key in self.failures:
            raise self.failures[key]
        return PULL_REQUEST_URL + "\n" if args[:2] == ["pr", "create"] else "gh version 0 (fake)\n"

    @property
    def pull_requests(self) -> list[dict]:
        return [call for call in self.calls if call["args"][:2] == ["pr", "create"]]

    def option(self, call: dict, name: str) -> str:
        args = call["args"]
        return args[args.index(name) + 1]


# --- Git --------------------------------------------------------------------------------------


class GitRepo:
    """Un vrai dépôt Git dans un dossier temporaire, avec un dépôt distant nu à côté."""

    def __init__(self, path: Path, remote: Path):
        self.path = path
        self.remote = remote

    @classmethod
    def create(cls, path: Path, remote: Path) -> GitRepo:
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True, capture_output=True)
        repo = cls(path, remote)
        repo.git("init", "-b", "main")
        repo.git("remote", "add", "origin", str(remote))
        return repo

    def git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=self.path, check=True, capture_output=True, text=True, encoding="utf-8"
        )
        return result.stdout

    def commit_all(self, message: str = "Initial commit") -> None:
        self.git("add", "-A")
        self.git("commit", "-m", message)

    def remote_git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "--git-dir", str(self.remote), *args],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.stdout

    def branch(self) -> str:
        return self.git("branch", "--show-current").strip()

    def merge(self, branch: str) -> None:
        """Merge la PR de `branch` dans `main`, y revient et supprime la branche, comme sur GitHub."""
        self.git("switch", "main")
        self.git("merge", "--no-ff", "-m", "Merge the pull request", branch)
        self.git("push", "origin", "main", f":{branch}")
        self.git("branch", "-d", branch)

    def remote_branches(self) -> list[str]:
        return self.remote_git("for-each-ref", "--format=%(refname:short)", "refs/heads").split()

    def changed_files(self, ref: str) -> list[str]:
        """Les fichiers touchés par le commit `ref` (relatif à son parent)."""
        return sorted(self.git("show", "--name-only", "--format=", ref).split())

    def status(self) -> list[str]:
        return [
            line for line in self.git("status", "--porcelain", "--untracked-files=all").split("\n") if line
        ]


# --- le banc d'essai -----------------------------------------------------------------------------


class Bench:
    """Un réentraînement prêt à lancer : tous les chemins, dépôt Git compris, sont dans `tmp_path`."""

    def __init__(self, tmp_path: Path):
        self.dataset_dir = tmp_path / "dataset"
        self.work_dir = tmp_path / "work"
        self.repo = GitRepo.create(tmp_path / "repo", tmp_path / "remote.git")
        self.lock = write_lock(self.repo.path / "models.lock.json")
        self.history = self.repo.path / "metrics-history.jsonl"
        (self.repo.path / "notes.txt").write_text("notes\n", encoding="utf-8")
        self.repo.commit_all()
        self.repo.git("push", "-u", "origin", "main")

    def set_lock(self, **fields) -> None:
        """Change l'épinglage de départ, committé : la commande refuse de démarrer sur un fichier modifié."""
        write_lock(self.lock, **fields)
        self.repo.commit_all("Change the pins")

    def run(self, *extra: str, models: Sequence[str] | None = ("classic",)) -> None:
        """Lance la commande ; `models=None` laisse son défaut (les deux modèles)."""
        retrain_cli.main(
            [
                *(["--models", *models] if models else []),
                "--dataset", str(self.dataset_dir),
                "--work-dir", str(self.work_dir),
                "--pin-file", str(self.lock),
                "--history", str(self.history),
                *extra,
            ]
        )  # fmt: skip

    @property
    def candidate(self) -> Path:
        return self.work_dir / "candidates" / "classic"

    def history_lines(self) -> list[dict]:
        content = self.history.read_bytes().decode("utf-8")
        return [json.loads(line) for line in content.split("\n") if line]

    def report(self) -> str:
        """Le fichier lisible de l'historique, à côté de `metrics-history.jsonl`."""
        return (self.repo.path / "docs" / "historique-modeles.md").read_text(encoding="utf-8")

    def pinned(self) -> dict:
        return json.loads(self.lock.read_text(encoding="utf-8"))
