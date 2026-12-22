"""`gh` : ce que la commande en exige avant d'entraîner. Aucun test ne lance le vrai programme.

Un seul lance un sous-processus, et seulement pour constater qu'il n'y a pas de `gh` (un PATH sans aucun
programme). Les autres, comme ceux de `test_retrain_publish.py`, remplacent `run_gh`.
"""

import pytest

from tag_suggest import pullrequest


def test_a_missing_gh_is_an_explicit_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))  # un dossier vide : aucun `gh` à trouver

    with pytest.raises(pullrequest.PullRequestError, match="gh.*introuvable"):
        pullrequest.require_gh(tmp_path)


def test_gh_is_asked_to_read_the_repository_without_changing_anything(tmp_path, gh_fake):
    pullrequest.require_gh(tmp_path)

    assert gh_fake.calls[-1]["args"] == ["repo", "view", "--json", "nameWithOwner"]
    assert all(call["cwd"] == tmp_path for call in gh_fake.calls)  # `gh` y trouve le dépôt GitHub


def test_a_gh_that_is_not_signed_in_is_told_both_ways_to_do_it(tmp_path, gh_fake):
    gh_fake.failures["repo"] = pullrequest.PullRequestError("gh repo view a échoué : HTTP 401")

    with pytest.raises(pullrequest.PullRequestError) as error:
        pullrequest.require_gh(tmp_path)

    for text in ("HTTP 401", "gh auth login", "GH_TOKEN"):
        assert text in str(error.value)
