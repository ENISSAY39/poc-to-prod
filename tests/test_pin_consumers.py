"""Ceux qui lisent les poids dans `models.lock.json` ne sont pas gênés par les champs du dataset.

Le fichier épingle les poids (`repo_id`, `revision`) et le dataset de réentraînement
(`dataset_repo_id`, `dataset_revision`, ticket #21). La CI, le déploiement et le build de l'image
lisent les poids sans token et ne doivent ni lire ni exiger les champs du dataset, qu'ils soient
absents, `null` ou renseignés.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess

import pytest

from tag_suggest.paths import REPO_ROOT

WEIGHTS_REVISION = "0123456789abcdef0123456789abcdef01234567"
DATASET_REVISION = "fedcba9876543210fedcba9876543210fedcba98"

LOCK_VARIANTS = {
    "avant le dataset": {"repo_id": "someone/models", "revision": WEIGHTS_REVISION},
    "dataset non épinglé": {
        "repo_id": "someone/models",
        "revision": WEIGHTS_REVISION,
        "dataset_repo_id": "someone/data",
        "dataset_revision": None,
    },
    "dataset épinglé": {
        "repo_id": "someone/models",
        "revision": WEIGHTS_REVISION,
        "dataset_repo_id": "someone/data",
        "dataset_revision": DATASET_REVISION,
    },
}


@pytest.fixture(params=LOCK_VARIANTS)
def lock_file(request, tmp_path):
    path = tmp_path / "models.lock.json"
    path.write_text(json.dumps(LOCK_VARIANTS[request.param]), encoding="utf-8")
    return path


def test_the_image_build_script_downloads_the_weights_revision_without_a_token(
    lock_file, tmp_path, monkeypatch
):
    spec = importlib.util.spec_from_file_location(
        "download_weights", REPO_ROOT / "docker" / "download_weights.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    calls = []
    monkeypatch.setattr(script, "snapshot_download", lambda **kwargs: calls.append(kwargs))
    dest = tmp_path / "artifacts"
    dest.mkdir()

    script.main(str(lock_file), str(dest))

    assert len(calls) == 1
    assert calls[0]["repo_id"] == "someone/models"
    assert calls[0]["revision"] == WEIGHTS_REVISION
    assert calls[0]["allow_patterns"] == ["classic/*", "bert/*"]
    assert not calls[0].get("token")
    assert (dest / "REVISION").read_text(encoding="utf-8").strip() == WEIGHTS_REVISION


def workflow_jq_filters():
    """Les filtres `jq -r '...' models.lock.json` des workflows (CI et déploiement)."""
    filters = []
    for workflow in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        filters += [
            (workflow.name, match) for match in re.findall(r"jq -r '([^']+)' models\.lock\.json", text)
        ]
    return filters


def test_the_workflows_read_the_pin_file_with_jq():
    assert {name for name, _ in workflow_jq_filters()} == {"ci.yml", "deploy.yml"}


@pytest.mark.skipif(
    shutil.which("jq") is None, reason="jq n'est pas installé (il l'est sur les runners GitHub)"
)
def test_the_workflows_still_read_the_weights_revision_with_jq(lock_file):
    for name, jq_filter in workflow_jq_filters():
        result = subprocess.run(
            ["jq", "-r", jq_filter, str(lock_file)], capture_output=True, text=True, check=True
        )

        assert result.stdout.strip() == WEIGHTS_REVISION, name
