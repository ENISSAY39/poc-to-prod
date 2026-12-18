"""Le sous-processus `gh` : ce que `run_gh` fait quand le programme n'existe pas (le reste est remplacé).

Les tests de `test_retrain_publish.py` remplacent `run_gh` ; celui-ci est le seul à lancer un vrai
sous-processus, et seulement pour constater qu'il n'y a pas de `gh` (un PATH sans aucun programme).
"""

import pytest

from tag_suggest import pullrequest


def test_a_missing_gh_is_an_explicit_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))  # un dossier vide : aucun `gh` à trouver

    with pytest.raises(pullrequest.PullRequestError, match="gh.*introuvable"):
        pullrequest.require_gh(tmp_path)
