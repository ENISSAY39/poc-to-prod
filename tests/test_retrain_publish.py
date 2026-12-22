"""`tag-suggest-retrain` (ADR-0016) : publier les modèles acceptés, les épingler et ouvrir la PR.

Même seam que `test_retrain_cli.py` : le point d'entrée de la commande, sur un petit dataset dans
`tmp_path`, avec le vrai modèle classique, le plus souvent seul, et des parcours complets avec un
DistilBERT minuscule, entraîné et converti en ONNX pour de vrai. Ce que la commande touche à l'extérieur
est remplacé ou isolé (voir `retrain_support.py`) :

- le Hub est un repo de poids qui garde ses révisions : on observe ce qu'il contient après la
  publication (le BERT est-il encore là ? la fiche ? les fichiers périmés ?) et on télécharge la
  révision épinglée, comme le font la CI et l'image ;
- `gh` est un enregistreur : on lit le titre, le corps et la base de la PR ;
- Git est le vrai, dans un dépôt temporaire avec un dépôt distant nu : « une nouvelle branche »,
  « ne committe que ces fichiers » et « pas de push sur main » se vérifient sur de vrais commits.

Aucun de ces tests ne touche au vrai Hub, à GitHub ni au dépôt du projet.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import HfHubHTTPError
from retrain_support import (
    PULL_REQUEST_URL,
    WEIGHTS_REPO,
    WEIGHTS_REVISION,
    publish_classic_that_knows,
    publish_same_classic,
    publish_weak_classic,
    tree_of,
)
from tiny_onnx import save_tiny_onnx

from tag_suggest import gitflow, history, history_report, hub, pullrequest
from tag_suggest.models.artifact import read_manifest, write_manifest

METRICS = ("precision@3", "recall@3", "f1_micro", "f1_macro")
REPORT = "docs/historique-modeles.md"
COMMITTED_FILES = [REPORT, "metrics-history.jsonl", "models.lock.json"]


@pytest.fixture
def weak(hub_fake, dataset):
    """Le Hub sert un modèle classique médiocre : le nouveau modèle sera accepté."""
    publish_weak_classic(hub_fake, dataset)


@pytest.fixture
def same(hub_fake, dataset, tmp_path):
    """Le Hub sert un modèle classique identique au nouveau : il sera refusé (aucun progrès)."""
    publish_same_classic(hub_fake, tmp_path, dataset)


def past_line(date: str, decision: str, historical: float, recent: float, **extra) -> dict:
    """Une ligne d'un réentraînement passé, de la forme de celles de la commande."""
    scores = lambda f1: {"precision@3": 0.3, "recall@3": 0.4, "f1_micro": f1, "f1_macro": 0.2}  # noqa: E731
    return {
        "date": date,
        "model": "classic",
        "commit": "abc1234",
        "data": {"revision": "sha256:past-data", "hub_revision": None, "newest_post": "2025-10-31"},
        "baseline_revision": None,
        "n_test": {"historical": 386, "recent": 2000},
        "old": {"historical_test": scores(0.1), "recent_test": scores(0.1)},
        "new": {"historical_test": scores(historical), "recent_test": scores(recent)},
        "memory_peak_mb": 190.0,
        "decision": decision,
        "reason": "une raison passée",
        "forced": False,
        "published_revision": None,
        **extra,
    }


# --- publier ce qui est accepté -----------------------------------------------------------------


def test_an_accepted_model_is_published_to_the_hub_in_one_commit(bench, hub_fake, weak):
    bench.run()

    (upload,) = hub_fake.uploads
    assert upload["repo_id"] == WEIGHTS_REPO
    assert upload.get("repo_type", "model") == "model"
    assert not upload.get("token")  # le token est celui de la machine, jamais écrit par le code
    classic = {path: content for path, content in hub_fake.tree.items() if path.startswith("classic/")}
    assert classic == {f"classic/{path}": content for path, content in tree_of(bench.candidate).items()}


def test_the_new_revision_is_pinned_and_recorded_as_the_published_revision(bench, hub_fake, weak):
    before = bench.pinned()

    bench.run()

    pinned = bench.pinned()
    assert pinned["revision"] == hub_fake.head
    assert pinned["revision"] != WEIGHTS_REVISION
    assert {key: value for key, value in pinned.items() if key != "revision"} == {
        key: value for key, value in before.items() if key != "revision"
    }  # le repo des poids et l'épinglage du dataset n'ont pas bougé
    assert b"\r" not in bench.lock.read_bytes()
    (line,) = bench.history_lines()
    assert line["published_revision"] == hub_fake.head
    assert line["baseline_revision"] == WEIGHTS_REVISION
    assert (line["decision"], line["forced"]) == ("accepted", False)


def test_the_pinned_revision_still_holds_both_models(bench, hub_fake, weak, tmp_path):
    bert = {"bert/manifest.json": b'{"type": "bert"}', "bert/model.safetensors": b"\x00bert weights\xff"}
    for path, content in bert.items():
        (hub_fake.published / path).parent.mkdir(exist_ok=True)
        (hub_fake.published / path).write_bytes(content)

    bench.run()

    (upload,) = hub_fake.uploads
    assert all(
        path.startswith("classic/") for path in upload["deleted"]
    )  # rien n'est supprimé hors de classic/
    downloaded = tmp_path / "downloaded"
    hub.download(downloaded, bench.lock)  # les deux modèles, à la révision épinglée, comme la CI et l'image
    assert {
        path: content for path, content in tree_of(downloaded).items() if path.startswith("bert/")
    } == bert
    assert tree_of(downloaded / "classic") == tree_of(bench.candidate)


def test_a_file_the_new_artifact_no_longer_has_is_removed_from_classic(bench, hub_fake, weak):
    (hub_fake.published / "classic" / "obsolete.txt").write_text("périmé", encoding="utf-8")

    bench.run()

    assert "classic/obsolete.txt" not in hub_fake.tree
    assert "classic/model.joblib" in hub_fake.tree


# --- la fiche du modèle ---------------------------------------------------------------------------


def test_the_model_card_is_in_the_same_commit_with_the_metrics_and_the_data_date(bench, hub_fake, weak):
    bench.run()

    (upload,) = hub_fake.uploads
    assert "README.md" in upload["added"]  # une seule révision pour les poids et la fiche
    card = hub_fake.tree["README.md"].decode("utf-8")
    (line,) = bench.history_lines()
    for test in ("historical_test", "recent_test"):
        for name in METRICS:
            assert f"{line['new'][test][name]:.4f}" in card
    assert "2026-03-01" in card  # le post le plus récent du dataset
    assert line["data"]["newest_post"] == "2026-03-01"
    assert line["data"]["revision"] in card
    assert "6 tags (le modèle remplacé en connaissait 6), ceux qui ont au moins 5 posts" in card
    assert b"\r" not in hub_fake.tree["README.md"]


def test_the_model_card_gives_the_scores_on_the_tags_of_the_replaced_model(bench, hub_fake, gh_fake):
    publish_classic_that_knows(hub_fake, ["python", "java"])

    bench.run()

    card = hub_fake.tree["README.md"].decode("utf-8")
    (line,) = bench.history_lines()
    restricted = line["restricted_to_published_tags"]
    assert "Sur les seuls 2 tags du modèle remplacé" in card
    assert f"{restricted['old']['recent_test']['f1_micro']:.4f}" in card
    (pr,) = gh_fake.pull_requests
    assert "2 tags (publié) -> 6 tags (nouveau)" in pr["stdin"]
    assert "sur les seuls 2 tags du modèle publié" in pr["stdin"]


def test_the_model_card_is_drawn_from_the_history_including_past_retrainings(bench, hub_fake, weak):
    history.append_records(
        bench.history,
        [past_line("2025-11-02T10:00:00+01:00", "refused", 0.1234, 0.5678)],
    )
    bench.repo.commit_all("Add a past retraining")

    bench.run()

    card = hub_fake.tree["README.md"].decode("utf-8")
    assert "0.1234" in card and "0.5678" in card  # la ligne passée, lue dans le fichier
    assert "2025-11-02" in card
    assert "refusé" in card


# --- le fichier lisible de l'historique ------------------------------------------------------------


def test_the_readable_history_of_the_pull_request_has_the_past_and_the_new_retraining(bench, hub_fake, weak):
    history.append_records(bench.history, [past_line("2025-11-02T10:00:00+01:00", "refused", 0.1, 0.1)])
    history_report.write(bench.history)
    bench.repo.commit_all("Add a past retraining")

    bench.run()

    committed = bench.repo.git("show", f"HEAD:{REPORT}")
    assert committed == history_report.render(history.read_records(bench.history))
    assert hub_fake.head in committed  # la révision publiée
    assert "## 2025-11-02 10:00, modèle classique : refusé\n" in committed


# --- Git et la PR -----------------------------------------------------------------------------------


def test_the_change_is_committed_on_a_new_dated_branch_and_pushed(bench, hub_fake, weak):
    main_before = bench.repo.git("rev-parse", "main").strip()
    remote_main_before = bench.repo.remote_git("rev-parse", "main").strip()

    bench.run()

    branch = bench.repo.branch()
    assert re.fullmatch(r"retrain/\d{8}-\d{6}", branch)
    assert sorted(bench.repo.remote_branches()) == sorted(["main", branch])
    assert bench.repo.remote_git("rev-parse", branch).strip() == bench.repo.git("rev-parse", "HEAD").strip()
    assert bench.repo.git("rev-parse", "main").strip() == main_before  # rien sur main, ni en local
    assert bench.repo.remote_git("rev-parse", "main").strip() == remote_main_before  # ni sur le distant
    assert bench.repo.changed_files(branch) == COMMITTED_FILES
    assert bench.repo.status() == []
    message = bench.repo.git("log", "-1", "--format=%B")
    assert "Co-Authored-By" not in message and "Generated with" not in message


def test_only_the_command_files_are_committed_whatever_else_the_user_has_changed(bench, hub_fake, weak):
    repo = bench.repo.path
    (repo / "notes.txt").write_text("modifié à la main\n", encoding="utf-8")  # suivi, modifié
    (repo / "staged.txt").write_text("prêt à committer\n", encoding="utf-8")
    bench.repo.git("add", "staged.txt")  # dans l'index
    (repo / "untracked.txt").write_text("nouveau\n", encoding="utf-8")  # inconnu de Git

    bench.run()

    assert bench.repo.changed_files(bench.repo.branch()) == COMMITTED_FILES
    assert sorted(bench.repo.status()) == sorted([" M notes.txt", "A  staged.txt", "?? untracked.txt"])


def test_a_pull_request_with_the_table_and_the_decision_is_opened(bench, hub_fake, gh_fake, weak, capsys):
    bench.run()

    (pr,) = gh_fake.pull_requests
    assert pr["cwd"].resolve() == bench.repo.path.resolve()
    assert gh_fake.option(pr, "--base") == "main"
    assert gh_fake.option(pr, "--head") == bench.repo.branch()
    assert gh_fake.option(pr, "--body-file") == "-"  # le corps passe par l'entrée standard, en UTF-8
    (line,) = bench.history_lines()
    title, body = gh_fake.option(pr, "--title"), pr["stdin"]
    assert "classique" in title
    assert f"{line['new']['recent_test']['f1_micro']:.4f}" in title
    assert "accepté" in body and line["reason"] in body
    for test in ("historical_test", "recent_test"):
        for name in METRICS:
            assert f"{line['old'][test][name]:.4f}" in body
            assert f"{line['new'][test][name]:.4f}" in body
    assert WEIGHTS_REVISION in body and hub_fake.head in body  # ancienne et nouvelle révision des poids
    assert "models.lock.json" in body
    assert "Generated with" not in body and "Co-Authored-By" not in body
    assert PULL_REQUEST_URL in capsys.readouterr().out


def test_the_base_branch_of_the_pull_request_can_be_chosen(bench, hub_fake, gh_fake, weak):
    bench.repo.git("switch", "-c", "develop")

    bench.run("--base", "develop")

    (pr,) = gh_fake.pull_requests
    assert gh_fake.option(pr, "--base") == "develop"


# --- ce qui est refusé ------------------------------------------------------------------------------


def test_when_everything_is_refused_nothing_is_published_nor_written(bench, hub_fake, gh_fake, same, capsys):
    lock_before = bench.lock.read_bytes()

    bench.run()

    assert hub_fake.uploads == []
    assert bench.lock.read_bytes() == lock_before  # la révision épinglée n'a pas bougé
    assert bench.repo.branch() == "main"
    assert bench.repo.remote_branches() == ["main"]
    assert gh_fake.pull_requests == []
    assert bench.repo.status() == []  # ni historique, ni rapport
    output = capsys.readouterr().out
    assert "Aucun modèle accepté : rien n'a été publié" in output
    assert "--force" in output

    bench.run()  # rien à committer ni à annuler avant de recommencer


def test_force_publishes_a_refused_model_and_the_history_says_so(bench, hub_fake, gh_fake, same):
    bench.run("--force")

    (line,) = bench.history_lines()
    assert (line["decision"], line["forced"]) == ("refused", True)
    assert line["published_revision"] == hub_fake.head
    assert bench.pinned()["revision"] == hub_fake.head
    (pr,) = gh_fake.pull_requests
    assert "forcé" in gh_fake.option(pr, "--title")
    assert (
        "--force" in pr["stdin"] and line["reason"] in pr["stdin"]
    )  # la PR dit qu'on a passé outre, et quoi
    assert ": refusé, publié avec --force\n" in bench.report()


def test_force_goes_over_the_memory_limit_too(bench, hub_fake, gh_fake, weak, memory_fake):
    memory_fake.peak_mb = 350.0

    bench.run("--force")

    (line,) = bench.history_lines()
    assert (line["decision"], line["forced"]) == ("refused", True)
    assert "mémoire" in line["reason"]
    assert line["published_revision"] == hub_fake.head


def test_force_on_an_accepted_model_is_not_noted_as_forced(bench, hub_fake, weak):
    bench.run("--force")

    (line,) = bench.history_lines()
    assert (line["decision"], line["forced"]) == ("accepted", False)


# --- les deux modèles ---------------------------------------------------------------------------------

ONNX_FILES = {
    "bert/manifest.json",
    "bert/metrics.json",
    "bert/model.onnx",
    "bert/model.onnx.data",
    "bert/test_post_ids.json",
    "bert/tokenizer.json",
}


def folder(tree: dict[str, bytes], model: str) -> dict[str, bytes]:
    return {path: content for path, content in tree.items() if path.startswith(f"{model}/")}


def test_the_first_distilbert_then_a_second_run_that_compares_with_it(
    bench, hub_fake, gh_fake, weak, tiny_distilbert, tmp_path, capsys
):
    write_manifest(hub_fake.published / "bert", "bert", ["python", "java"], [])  # l'ancien BERT, en torch
    (hub_fake.published / "bert" / "model.safetensors").write_bytes(b"old bert")

    bench.run(models=None)

    # Un seul commit du Hub, une seule PR, une ligne par modèle.
    assert len(hub_fake.uploads) == len(gh_fake.pull_requests) == 1
    downloaded = tmp_path / "downloaded"
    hub.download(downloaded, bench.lock)  # à la révision épinglée, comme la CI et l'image
    assert folder(tree_of(downloaded), "bert").keys() == ONNX_FILES  # l'ancien BERT a disparu
    for model in ("classic", "bert"):
        assert tree_of(downloaded / model) == tree_of(bench.work_dir / "candidates" / model)
    classic, bert = bench.history_lines()
    assert (classic["model"], classic["decision"], classic["reference"]) == ("classic", "accepted", None)
    assert (bert["model"], bert["decision"], bert["old"]) == ("bert", "accepted", None)
    assert bert["reference"] == {"model": "classic", "candidate": True, **classic["new"]}
    assert classic["published_revision"] == bert["published_revision"] == bench.pinned()["revision"]
    assert "## À décider : premier DistilBERT" in gh_fake.pull_requests[0]["stdin"]
    assert "réentraînement : DistilBERT" in capsys.readouterr().out

    bench.repo.merge(bench.repo.branch())
    before = bench.repo.git("rev-parse", "HEAD")
    bench.run(models=None)  # les mêmes données : aucun des deux ne progresse

    old = read_manifest(bench.work_dir / "published" / "bert")
    assert (old.type, old.data_revision) == ("bert-onnx", bert["data"]["revision"])
    output = capsys.readouterr().out
    assert output.count("décision : refusé (F1 micro récent") == 2
    assert "premier modèle" not in output  # DistilBERT est jugé face à son prédécesseur
    assert len(hub_fake.uploads) == len(gh_fake.pull_requests) == 1
    assert bench.repo.git("rev-parse", "HEAD") == before and bench.repo.branch() == "main"
    assert bench.repo.status() == []


def test_a_better_distilbert_is_published_next_to_a_refused_classic_model(
    bench, hub_fake, gh_fake, same, tiny_distilbert
):
    save_tiny_onnx(hub_fake.published / "bert")  # ne connaît que trois des six tags
    published = folder(tree_of(hub_fake.published), "classic")

    bench.run(models=None)

    classic, bert = bench.history_lines()
    assert (classic["decision"], classic["published_revision"]) == ("refused", None)
    assert (bert["decision"], bert["published_revision"]) == ("accepted", hub_fake.head)
    assert bert["old"]["recent_test"]["f1_micro"] < bert["new"]["recent_test"]["f1_micro"]
    assert folder(hub_fake.tree, "classic") == published
    assert folder(hub_fake.tree, "bert").keys() == ONNX_FILES
    assert "modèle classique : refusé\n" in bench.report() and "DistilBERT : accepté\n" in bench.report()
    (pr,) = gh_fake.pull_requests
    assert "modèle classique refusé, DistilBERT accepté" in gh_fake.option(pr, "--title")
    assert bench.repo.changed_files(bench.repo.branch()) == COMMITTED_FILES


def test_a_distilbert_over_its_own_memory_limit_does_not_stop_the_classic_model(
    bench, hub_fake, gh_fake, weak, tiny_distilbert, tmp_path
):
    save_tiny_onnx(hub_fake.published / "bert")
    published = folder(tree_of(hub_fake.published), "bert")
    summary = tmp_path / "summary.md"

    bench.run("--memory-limit-mb", "bert=100", "--summary", str(summary), models=None)

    classic, bert = bench.history_lines()
    assert (classic["decision"], bert["decision"]) == ("accepted", "refused")
    assert "limite de 100 Mo" in bert["reason"]
    assert folder(hub_fake.tree, "bert") == published
    content = summary.read_text(encoding="utf-8")
    assert "À publier : modèle classique." in content
    assert "### Modèle classique\n\n**Décision : accepté.**" in content
    assert "### DistilBERT\n\n**Décision : refusé.**" in content
    assert content.endswith(f"PR : {PULL_REQUEST_URL}\n")


# --- l'option qui ne publie rien ---------------------------------------------------------------------


def test_no_publish_trains_and_compares_but_changes_nothing(bench, hub_fake, gh_fake, weak, capsys):
    lock_before = bench.lock.read_bytes()

    bench.run("--no-publish")

    assert hub_fake.uploads == []
    assert bench.lock.read_bytes() == lock_before
    assert (
        not bench.history.exists()
    )  # un essai ne laisse aucune ligne : le vrai lancement n'en serait pas bloqué
    assert not (bench.repo.path / REPORT).exists()
    assert gh_fake.calls == []
    assert bench.repo.branch() == "main"
    assert bench.repo.status() == []
    assert bench.candidate.is_dir()  # le nouvel artefact reste à regarder
    output = capsys.readouterr().out
    assert "accepté" in output and "essai" in output.lower()


def forget_git_identity(bench, monkeypatch, *roles: str) -> None:
    """Git ne sait plus qui committe, et ne le devine pas d'après la machine (selon elle, il y arrive)."""
    for role in roles:
        monkeypatch.delenv(f"GIT_{role}_NAME")
        monkeypatch.delenv(f"GIT_{role}_EMAIL")
    bench.repo.git("config", "user.useConfigOnly", "true")


def test_no_publish_needs_no_token_no_gh_no_git_identity_and_no_clean_repository(
    bench, hub_fake, gh_fake, weak, monkeypatch
):
    monkeypatch.setattr(hub, "get_token", lambda: None)
    hub_fake.write_denied = ConnectionError("le Hub ne doit pas être interrogé")
    forget_git_identity(bench, monkeypatch, "AUTHOR", "COMMITTER")
    gh_fake.failures["--version"] = pullrequest.PullRequestError("gh est introuvable")
    bench.lock.write_text(bench.lock.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # modifié

    bench.run("--no-publish")

    assert bench.candidate.is_dir()


def test_force_and_no_publish_contradict_each_other(bench, weak):
    with pytest.raises(SystemExit) as stop:
        bench.run("--force", "--no-publish")

    assert stop.value.code == 2
    assert not bench.work_dir.exists()


# --- le garde-fou : ne pas démarrer ----------------------------------------------------------------------


def nothing_was_done(bench, hub_fake) -> None:
    assert hub_fake.downloads == [] and hub_fake.uploads == []
    assert not bench.work_dir.exists()  # ni modèle publié téléchargé, ni entraînement
    assert bench.repo.branch() == "main"


@pytest.mark.parametrize(
    "modified", ["the pin file", "the tracked history", "an untracked history", "the readable history"]
)
def test_it_refuses_to_start_when_a_file_it_commits_is_already_modified(bench, hub_fake, weak, modified):
    if modified == "the pin file":
        bench.lock.write_text(
            bench.lock.read_text(encoding="utf-8").replace("someone", "other"), encoding="utf-8"
        )
    elif modified == "the readable history":
        (bench.repo.path / "docs").mkdir()
        (bench.repo.path / REPORT).write_text("modifié à la main\n", encoding="utf-8")
    else:
        bench.history.write_text(
            json.dumps(past_line("2025-11-02", "refused", 0.1, 0.1)) + "\n", encoding="utf-8"
        )
        if modified == "the tracked history":
            bench.repo.commit_all("Track the history")
            bench.history.write_text(bench.history.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="modifications non committées") as stop:
        bench.run()

    assert "refusé" not in str(stop.value)  # un refus ne laisse plus rien à committer
    nothing_was_done(bench, hub_fake)


def test_it_refuses_to_start_away_from_the_base_branch(bench, hub_fake, weak):
    bench.repo.git("switch", "-c", "feature/other")

    with pytest.raises(SystemExit, match="main"):
        bench.run()

    assert hub_fake.downloads == [] and hub_fake.uploads == []
    assert not bench.work_dir.exists()


def test_it_refuses_to_start_outside_a_git_repository(bench, hub_fake, weak, tmp_path):
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "models.lock.json").write_bytes(bench.lock.read_bytes())

    with pytest.raises(SystemExit, match="dépôt Git"):
        bench.run("--pin-file", str(loose / "models.lock.json"), "--history", str(loose / "history.jsonl"))

    nothing_was_done(bench, hub_fake)


def test_it_refuses_to_start_without_a_hub_token(bench, hub_fake, weak, monkeypatch):
    monkeypatch.setattr(hub, "get_token", lambda: None)

    with pytest.raises(SystemExit, match="HF_TOKEN"):
        bench.run()

    nothing_was_done(bench, hub_fake)


def test_it_refuses_to_start_when_the_token_cannot_write_the_weights(bench, hub_fake, weak):
    response = SimpleNamespace(status_code=403, headers={}, text="", request=SimpleNamespace())
    hub_fake.write_denied = HfHubHTTPError("403 Forbidden", response=response)

    with pytest.raises(SystemExit, match="ne peut pas écrire dans someone/models"):
        bench.run()

    assert [check["repo_id"] for check in hub_fake.auth_checks] == [WEIGHTS_REPO]
    nothing_was_done(bench, hub_fake)


def test_it_refuses_to_start_without_gh(bench, hub_fake, gh_fake, weak):
    gh_fake.failures["--version"] = pullrequest.PullRequestError("gh (GitHub CLI) est introuvable")

    with pytest.raises(SystemExit, match="gh"):
        bench.run()

    nothing_was_done(bench, hub_fake)


def test_it_refuses_to_start_when_gh_cannot_read_the_repository(bench, hub_fake, gh_fake, weak):
    gh_fake.failures["repo"] = pullrequest.PullRequestError("gh repo view a échoué : HTTP 401")

    with pytest.raises(SystemExit, match="gh auth login.*GH_TOKEN"):
        bench.run()

    assert gh_fake.calls[-1]["cwd"].resolve() == bench.repo.path.resolve()
    nothing_was_done(bench, hub_fake)


@pytest.mark.parametrize("role", ["AUTHOR", "COMMITTER"])
def test_it_refuses_to_start_when_git_does_not_know_who_commits(bench, hub_fake, weak, monkeypatch, role):
    forget_git_identity(bench, monkeypatch, role)  # il faut les deux pour committer

    with pytest.raises(SystemExit, match="identité") as stop:
        bench.run()

    nothing_was_done(bench, hub_fake)
    assert "git config user.name" in str(stop.value) and "git config user.email" in str(stop.value)
    bench.repo.git("config", "user.name", "Test")
    bench.repo.git("config", "user.email", "test@example.invalid")
    gitflow.require_identity(bench.repo.path)  # ces commandes suffisent


# --- les échecs : un état cohérent et un message clair -----------------------------------------------------


def test_a_failure_while_writing_the_readable_history_keeps_the_publication_and_says_how_to_finish(
    bench, hub_fake, gh_fake, weak, monkeypatch
):
    def broken(history_file):
        raise OSError("disque plein")

    monkeypatch.setattr(history_report, "write", broken)

    with pytest.raises(SystemExit) as stop:
        bench.run()

    message = str(stop.value)
    assert hub_fake.head in message and "disque plein" in message
    assert "python -m tag_suggest.history_report" in message
    assert bench.pinned()["revision"] == hub_fake.head  # la publication et sa ligne restent
    assert bench.history_lines()[0]["published_revision"] == hub_fake.head
    assert bench.repo.branch() == "main" and gh_fake.pull_requests == []


def test_a_hub_failure_leaves_everything_as_it_was_and_a_second_try_works(bench, hub_fake, gh_fake, weak):
    lock_before = bench.lock.read_bytes()
    hub_fake.failure = ConnectionError("réseau coupé")

    with pytest.raises(SystemExit) as stop:
        bench.run()

    assert "réseau coupé" in str(stop.value)
    assert "rien n'a été modifié" in str(stop.value).lower()
    assert bench.lock.read_bytes() == lock_before
    assert not bench.history.exists()
    assert bench.repo.branch() == "main" and bench.repo.remote_branches() == ["main"]
    assert bench.repo.status() == []
    assert gh_fake.pull_requests == []

    hub_fake.failure = None
    bench.run()
    assert bench.pinned()["revision"] == hub_fake.head


def test_a_failure_while_pinning_leaves_the_pin_file_whole_and_names_the_published_revision(
    bench, hub_fake, gh_fake, weak, monkeypatch
):
    lock_before = bench.lock.read_bytes()
    real_replace = os.replace

    def replace(source, destination):
        if Path(destination).name == "models.lock.json":
            raise OSError("disque plein")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", replace)

    with pytest.raises(SystemExit) as stop:
        bench.run()

    assert hub_fake.head in str(stop.value)  # publiée sur le Hub, à épingler à la main
    assert "disque plein" in str(stop.value)
    assert bench.lock.read_bytes() == lock_before
    assert list(bench.repo.path.glob(".models.lock.json.*")) == []  # pas de fichier temporaire oublié
    assert not bench.history.exists()
    assert bench.repo.status() == [] and gh_fake.pull_requests == []


def test_a_failure_while_writing_the_history_gives_the_old_pin_back(
    bench, hub_fake, gh_fake, weak, monkeypatch
):
    lock_before = bench.lock.read_bytes()

    def broken(path, records):
        raise OSError("disque plein")

    monkeypatch.setattr(history, "append_records", broken)

    with pytest.raises(SystemExit) as stop:
        bench.run()

    assert hub_fake.head in str(stop.value)
    assert bench.lock.read_bytes() == lock_before  # jamais d'épinglage sans sa ligne d'historique
    assert bench.repo.branch() == "main" and bench.repo.status() == []
    assert gh_fake.pull_requests == []


def test_a_push_failure_leaves_a_committed_branch_and_says_how_to_finish(
    bench, hub_fake, gh_fake, weak, tmp_path
):
    bench.repo.git("remote", "set-url", "origin", str(tmp_path / "missing.git"))

    with pytest.raises(SystemExit) as stop:
        bench.run()

    branch, message = bench.repo.branch(), str(stop.value)
    assert branch.startswith("retrain/")
    assert branch in message and hub_fake.head in message
    assert f"\n  git push -u origin {branch}\n" in message  # une commande par ligne
    assert "&&" not in message
    assert bench.repo.changed_files(branch) == COMMITTED_FILES  # le commit est fait
    assert bench.pinned()["revision"] == hub_fake.head
    assert gh_fake.pull_requests == []


def test_a_gh_failure_leaves_a_pushed_branch_and_says_how_to_open_the_pull_request(
    bench, hub_fake, gh_fake, weak
):
    gh_fake.failures["pr"] = pullrequest.PullRequestError("authentification refusée")

    with pytest.raises(SystemExit) as stop:
        bench.run()

    branch, message = bench.repo.branch(), str(stop.value)
    assert "authentification refusée" in message
    assert branch in message and "gh pr create" in message
    assert branch in bench.repo.remote_branches()  # la branche est poussée
    assert bench.repo.status() == []
