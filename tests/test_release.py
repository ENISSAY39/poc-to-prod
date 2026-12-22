"""Publier et proposer les modèles acceptés (`release.py`), sans entraînement ni ligne de commande.

Les résultats (`ModelOutcome`) sont construits à la main sur de petits artefacts valides ; le Hub, `gh` et
le dépôt Git sont ceux de `retrain_support.py`. Ce que la commande fait autour (garde-fous, options) est
dans `test_retrain_publish.py`.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import joblib
import pytest
from retrain_support import (
    DATASET_REVISION,
    PULL_REQUEST_URL,
    WEIGHTS_REPO,
    WEIGHTS_REVISION,
    Bench,
    tree_of,
)
from tiny_onnx import save_tiny_onnx

from tag_suggest import (
    acceptance,
    gitflow,
    history,
    history_report,
    hub,
    model_card,
    pullrequest,
    release,
    retrain,
)
from tag_suggest.models.artifact import write_manifest

NOW = datetime(2027, 1, 20, 4, 5, 6)
BRANCH = "retrain/20270120-040506"
NEW_DATASET_REVISION = "11112222333344445555666677778888aaaabbbb"
OLD_BERT = {"bert/manifest.json": b'{"type": "bert"}', "bert/model.safetensors": b"old bert"}


def metrics(f1_micro: float) -> dict[str, float]:
    return {"precision@3": 0.3, "recall@3": 0.4, "f1_micro": f1_micro, "f1_macro": 0.2}


OLD = retrain.Scores(historical=metrics(0.4001), recent=metrics(0.4107))
NEW = retrain.Scores(historical=metrics(0.4002), recent=metrics(0.4200))


@pytest.fixture
def outcome(tmp_path):
    """Fabrique un résultat, avec son artefact : `outcome("bert", accepted=False)`."""

    def make(model: str, accepted: bool = True, **fields) -> retrain.ModelOutcome:
        directory = tmp_path / "candidates" / model
        if model == "bert":
            save_tiny_onnx(directory)
        else:
            write_manifest(directory, "classic", ["python", "java"], ["scikit-learn"])
            joblib.dump("un modèle", directory / "model.joblib")
        reason = f"raison du {model}"
        values = {"old": OLD, "new": NEW, "memory_mb": 150.0, "old_vocabulary_size": 2, **fields}
        return retrain.ModelOutcome(
            model=model,
            candidate_dir=directory,
            decision=acceptance.Decision(accepted, reason),
            new_vocabulary_size=3,
            **values,
        )

    return make


@pytest.fixture
def first_bert(outcome):
    """Un premier DistilBERT : ni prédécesseur, ni seuil de F1, le modèle classique comme référence."""

    def make(accepted: bool = True, **fields) -> retrain.ModelOutcome:
        reference = retrain.Reference("classic", candidate=True, scores=NEW)
        return outcome("bert", accepted, old=None, old_vocabulary_size=None, reference=reference, **fields)

    return make


@pytest.fixture
def bench(tmp_path, hub_fake, gh_fake, isolated_git) -> Bench:
    """Le dépôt et ses fichiers ; le Hub contient un modèle classique et l'ancien BERT."""
    for path, content in {"classic/model.joblib": b"old classic", "README.md": b"old", **OLD_BERT}.items():
        (hub_fake.published / path).parent.mkdir(exist_ok=True)
        (hub_fake.published / path).write_bytes(content)
    return Bench(tmp_path)


@pytest.fixture
def record_of(dataset):
    return lambda outcome: retrain.history_record(
        outcome,
        dataset,
        date=NOW.isoformat(),
        dataset_hub_revision=DATASET_REVISION,
        baseline_revision=WEIGHTS_REVISION,
    )


@pytest.fixture
def publish(bench, record_of):
    def run(*outcomes, **options) -> list[retrain.ModelOutcome]:
        return release.publish(
            outcomes, record_of, pin_file=bench.lock, history_file=bench.history, **options
        )

    return run


@pytest.fixture
def propose(bench, record_of):
    def run(outcomes, **options) -> tuple[str, str]:
        files = [bench.lock, bench.history, history_report.report_path(bench.history)]
        top = Path(bench.repo.git("rev-parse", "--show-toplevel").strip())
        checkout = gitflow.Checkout(
            top, tuple(file.relative_to(bench.repo.path).as_posix() for file in files)
        )
        records = [record_of(outcome) for outcome in outcomes]
        return release.propose(
            outcomes, records, checkout, base="main", repo_id=WEIGHTS_REPO, now=NOW, **options
        )

    return run


def folder(hub_fake, model: str) -> dict[str, bytes]:
    return {path: content for path, content in hub_fake.tree.items() if path.startswith(f"{model}/")}


def artifact(outcome) -> dict[str, bytes]:
    return {f"{outcome.model}/{path}": data for path, data in tree_of(outcome.candidate_dir).items()}


# --- ce qui est publié ----------------------------------------------------------------------------


def test_two_accepted_models_make_one_hub_commit_one_branch_and_one_pull_request(
    bench, hub_fake, gh_fake, outcome, publish, propose
):
    classic, bert = outcome("classic"), outcome("bert")

    published = publish(classic, bert)
    branch, url = propose(published)

    (upload,) = hub_fake.uploads
    assert "README.md" in upload["added"]  # la fiche, dans le même commit
    assert folder(hub_fake, "classic") == artifact(classic)
    assert folder(hub_fake, "bert") == artifact(bert)  # l'ancien BERT a laissé sa place en entier
    assert [result.published_revision for result in published] == [hub_fake.head, hub_fake.head]
    assert [(line["model"], line["published_revision"]) for line in bench.history_lines()] == [
        ("classic", hub_fake.head),
        ("bert", hub_fake.head),
    ]
    assert bench.pinned()["revision"] == hub_fake.head
    assert (branch, url) == (BRANCH, PULL_REQUEST_URL)
    assert sorted(bench.repo.remote_branches()) == ["main", BRANCH]
    assert bench.repo.git("rev-list", "--count", f"main..{BRANCH}").strip() == "1"
    assert bench.repo.changed_files(BRANCH) == [
        "docs/historique-modeles.md",
        "metrics-history.jsonl",
        "models.lock.json",
    ]
    assert len(gh_fake.pull_requests) == 1


@pytest.mark.parametrize(("accepted", "refused"), [("classic", "bert"), ("bert", "classic")])
def test_a_refused_model_is_noted_but_its_weights_are_never_sent(
    bench, hub_fake, gh_fake, outcome, publish, propose, accepted, refused
):
    before = folder(hub_fake, refused)
    good, bad = outcome(accepted), outcome(refused, accepted=False)

    published = publish(good, bad)
    propose(published)

    assert len(hub_fake.uploads) == 1
    assert not set(artifact(bad).values()) & set(hub_fake.tree.values())  # aucun fichier du candidat refusé
    assert folder(hub_fake, refused) == before
    assert folder(hub_fake, accepted) == artifact(good)
    assert [result.published_revision for result in published] == [hub_fake.head, None]
    line = {line["model"]: line for line in bench.history_lines()}[refused]
    assert (line["decision"], line["forced"], line["published_revision"]) == ("refused", False, None)
    names = {"classic": "modèle classique", "bert": "DistilBERT"}
    assert f"{names[refused]} : refusé\n" in bench.report()
    assert "aucune (modèle non publié)" in bench.report()
    assert f"| {names[refused]} | refusé |" in hub_fake.tree["README.md"].decode("utf-8")
    (pr,) = gh_fake.pull_requests
    assert f"{names[refused]} refusé" in gh_fake.option(pr, "--title")
    assert f"Aucun poids n'est publié pour le {names[refused]}" in pr["stdin"]
    assert f"`{accepted}/` est remplacé ; `{refused}/` reste celui de l'ancienne révision" in pr["stdin"]


def test_a_distilbert_whose_pull_request_was_closed_does_not_come_back_with_the_next_one(
    bench, hub_fake, outcome, first_bert, publish, propose
):
    propose(publish(outcome("classic"), first_bert()))
    bench.repo.git("switch", "main")  # la PR est fermée sans merge
    assert bench.pinned()["revision"] == WEIGHTS_REVISION
    assert folder(hub_fake, "bert") != OLD_BERT  # mais la tête du repo des poids a le DistilBERT écarté

    publish(outcome("classic"), first_bert(accepted=False))

    pinned = hub_fake.commits[bench.pinned()["revision"]]
    assert {path: data for path, data in pinned.items() if path.startswith("bert/")} == OLD_BERT
    assert "## Ancien BERT (`bert/`)" in pinned["README.md"].decode("utf-8")


def test_nothing_to_publish_is_a_programming_error_without_any_effect(bench, hub_fake, outcome, publish):
    with pytest.raises(ValueError, match="aucun modèle à publier"):
        publish(outcome("classic", accepted=False), outcome("bert", accepted=False))

    assert hub_fake.uploads == []
    assert bench.repo.status() == []


def test_a_forced_model_is_published_with_its_refusal_next_to_an_accepted_one(
    bench, hub_fake, gh_fake, outcome, publish, propose
):
    forced = outcome("classic", accepted=False, forced=True)

    propose(publish(forced, outcome("bert")))

    assert folder(hub_fake, "classic") == artifact(forced)
    line = bench.history_lines()[0]
    assert (line["decision"], line["forced"], line["published_revision"]) == ("refused", True, hub_fake.head)
    (pr,) = gh_fake.pull_requests
    assert "modèle classique forcé" in gh_fake.option(pr, "--title")
    assert "Le seuil d'acceptation a refusé le modèle classique" in pr["stdin"]
    assert "Le seuil d'acceptation a refusé le DistilBERT" not in pr["stdin"]


# --- ce que dit la PR -------------------------------------------------------------------------------


def test_the_pull_request_and_the_commit_give_the_fate_of_each_model(
    bench, hub_fake, gh_fake, outcome, publish, propose
):
    published = publish(outcome("classic"), outcome("bert", accepted=False))
    propose(published)

    (pr,) = gh_fake.pull_requests
    assert gh_fake.option(pr, "--title") == (
        "Réentraînement : modèle classique accepté (F1 micro récent 0.4107 → 0.4200), DistilBERT refusé"
    )
    assert gh_fake.option(pr, "--base") == "main" and gh_fake.option(pr, "--head") == BRANCH
    body = pr["stdin"]
    assert retrain.summary_markdown(published) in body
    assert WEIGHTS_REVISION in body and hub_fake.head in body
    assert "2 lignes ajoutées" in body
    message = bench.repo.git("log", "-1", "--format=%B")
    assert message.startswith(f"Publish the retrained classic model: pin weights {hub_fake.head[:8]}\n\n")
    assert "Classic model: accepted (raison du classic)" in message
    assert "DistilBERT: refused, not published (raison du bert)" in message


def test_the_reviewer_of_a_first_distilbert_is_told_the_decision_is_theirs(
    bench, hub_fake, gh_fake, outcome, first_bert, publish, propose
):
    propose(publish(outcome("classic"), first_bert()))

    (pr,) = gh_fake.pull_requests
    title, body = gh_fake.option(pr, "--title"), pr["stdin"]
    assert title.endswith("DistilBERT : premier modèle, à juger au merge")
    assert "## À décider : premier DistilBERT" in body
    assert "c'est à vous de décider" in body
    assert "`TAG_SUGGEST_MODELS`" in body  # le merge n'active pas BERT en ligne à lui seul
    assert "la fermer écarte aussi le modèle classique" in body
    assert "Pour ne garder que le modèle classique, fermez-la et relancez avec `--models classic`." in body
    # Le fichier et la fiche le diront encore après le merge : ils ne parlent pas de le juger.
    assert "DistilBERT : premier modèle, sans prédécesseur\n" in bench.report()
    assert "à juger" not in bench.report()
    assert "| DistilBERT | premier modèle, sans prédécesseur |" in hub_fake.tree["README.md"].decode("utf-8")
    line = bench.history_lines()[1]
    assert line["old"] is None and line["reference"]["model"] == "classic"
    assert line["published_revision"] == hub_fake.head


def test_a_first_distilbert_published_alone_has_no_other_model_to_keep(
    gh_fake, outcome, first_bert, publish, propose
):
    propose(publish(outcome("classic", accepted=False), first_bert()))

    (pr,) = gh_fake.pull_requests
    assert "## À décider : premier DistilBERT" in pr["stdin"]
    assert "--models" not in pr["stdin"] and "la fermer écarte" not in pr["stdin"]


def test_a_refused_first_distilbert_leaves_nothing_to_decide(gh_fake, outcome, first_bert, publish, propose):
    propose(publish(outcome("classic"), first_bert(accepted=False)))

    (pr,) = gh_fake.pull_requests
    assert "À décider" not in pr["stdin"]


def test_a_model_without_a_recent_test_can_only_be_forced_and_the_title_says_so(
    gh_fake, outcome, publish, propose
):
    old, new = replace(OLD, recent=None), replace(NEW, recent=None)

    propose(publish(outcome("classic", accepted=False, forced=True, old=old, new=new)))

    (pr,) = gh_fake.pull_requests
    assert gh_fake.option(pr, "--title") == "Réentraînement : modèle classique forcé (sans test récent)"


def test_the_verdict_is_the_same_in_the_pull_request_and_in_the_history(outcome, first_bert, record_of):
    for make in (lambda *args, **fields: outcome("classic", *args, **fields), first_bert):
        for result in (make(), make(False), make(False, forced=True)):
            assert model_card.verdict(record_of(result)) == retrain.verdict_text(result)


# --- l'épinglage du dataset -------------------------------------------------------------------------


def test_the_dataset_revision_is_pinned_in_the_same_commit_as_the_weights(
    bench, hub_fake, gh_fake, outcome, publish, propose
):
    before = bench.pinned()

    published = publish(outcome("classic"), dataset_revision=NEW_DATASET_REVISION)
    propose(published, dataset_revision=NEW_DATASET_REVISION)

    assert bench.pinned() == {
        **before,
        "revision": hub_fake.head,
        "dataset_revision": NEW_DATASET_REVISION,
    }
    assert NEW_DATASET_REVISION in bench.repo.git("show", f"{BRANCH}:models.lock.json")
    (pr,) = gh_fake.pull_requests
    assert NEW_DATASET_REVISION in pr["stdin"]
    assert NEW_DATASET_REVISION in bench.repo.git("log", "-1", "--format=%B")


def test_without_a_dataset_revision_its_pin_does_not_move(bench, outcome, publish):
    publish(outcome("classic"))

    assert bench.pinned()["dataset_revision"] == DATASET_REVISION


def test_a_dataset_revision_without_a_dataset_repo_is_refused_before_publishing(
    bench, hub_fake, outcome, publish
):
    bench.lock.write_text(f'{{"repo_id": "{WEIGHTS_REPO}", "revision": "{WEIGHTS_REVISION}"}}\n')

    with pytest.raises(retrain.RetrainError, match="dataset_repo_id"):
        publish(outcome("classic"), dataset_revision=NEW_DATASET_REVISION)

    assert hub_fake.uploads == []


# --- les échecs ---------------------------------------------------------------------------------------


def fail_when_replacing(monkeypatch, name: str, attempts: set[int]) -> None:
    """Fait échouer les remplacements de `name` dont le numéro (à partir de 1) est dans `attempts`."""
    real_replace, count = os.replace, 0

    def replace_file(source, destination):
        nonlocal count
        if Path(destination).name == name:
            count += 1
            if count in attempts:
                raise OSError("disque plein")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", replace_file)


def test_when_the_dataset_cannot_be_pinned_the_weights_pin_is_given_back(
    bench, hub_fake, outcome, publish, monkeypatch
):
    before = bench.lock.read_bytes()
    fail_when_replacing(monkeypatch, "models.lock.json", {2})  # les poids, puis le dataset

    with pytest.raises(retrain.RetrainError) as error:
        publish(outcome("classic"), dataset_revision=NEW_DATASET_REVISION)

    assert hub_fake.head in str(error.value) and "disque plein" in str(error.value)
    assert "a ses épinglages d'origine" in str(error.value)
    assert bench.lock.read_bytes() == before
    assert not bench.history.exists()


def test_when_the_pins_cannot_be_given_back_the_message_does_not_pretend_they_were(
    bench, hub_fake, outcome, publish, monkeypatch
):
    fail_when_replacing(monkeypatch, "models.lock.json", {2, 3})  # le dataset, puis le retour en arrière

    with pytest.raises(retrain.RetrainError) as error:
        publish(outcome("classic"), dataset_revision=NEW_DATASET_REVISION)

    assert bench.pinned()["revision"] == hub_fake.head  # l'état réel
    assert "n'a pas pu être remis" in str(error.value)
    assert "git restore models.lock.json" in str(error.value)
    assert "a ses épinglages d'origine" not in str(error.value)


def test_a_history_failure_gives_both_pins_back(bench, hub_fake, outcome, publish, monkeypatch):
    before = bench.lock.read_bytes()

    def broken(path, records):
        raise OSError("disque plein")

    monkeypatch.setattr(history, "append_records", broken)

    with pytest.raises(retrain.RetrainError, match="l'historique n'a pas pu être complété"):
        publish(outcome("classic"), dataset_revision=NEW_DATASET_REVISION)

    assert bench.lock.read_bytes() == before


def test_when_the_other_model_cannot_be_downloaded_nothing_is_published(
    bench, hub_fake, outcome, publish, monkeypatch
):
    def broken(**kwargs):
        raise ConnectionError("réseau coupé")

    monkeypatch.setattr(hub, "snapshot_download", broken)

    with pytest.raises(retrain.RetrainError, match="réseau coupé\nRien n'a été modifié"):
        publish(outcome("classic"))

    assert hub_fake.uploads == []
    assert bench.repo.status() == []


def test_an_invalid_artifact_stops_the_whole_publication(bench, hub_fake, outcome, publish):
    classic, bert = outcome("classic"), outcome("bert")
    (bert.candidate_dir / "model.onnx").unlink()

    with pytest.raises(Exception, match="n'est pas un artefact valide"):
        publish(classic, bert)

    assert hub_fake.uploads == []  # pas de publication partielle : ni l'un, ni l'autre
    assert bench.repo.status() == []


def test_a_commit_failure_on_the_new_branch_gives_commands_that_work(
    bench, hub_fake, gh_fake, outcome, publish, propose
):
    published = publish(outcome("classic"))
    bench.repo.git("config", "commit.gpgSign", "true")  # Git refuse le commit, une fois la branche créée
    bench.repo.git("config", "gpg.program", "no-such-program")

    with pytest.raises(retrain.RetrainError) as error:
        propose(published)

    message = str(error.value)
    assert hub_fake.head in message
    assert bench.repo.branch() == BRANCH
    assert "git switch -c" not in message  # la branche existe déjà : la recréer échouerait
    assert "&&" not in message  # PowerShell 5.1 ne le connaît pas : une commande par ligne
    commands = [line.strip() for line in message.splitlines() if line.startswith("  ")]
    assert commands[-1] == f"gh pr create --base main --head {BRANCH}"
    assert gh_fake.pull_requests == []

    # Les commandes données marchent, et ne committent rien d'autre que les fichiers de la commande.
    bench.repo.git("config", "commit.gpgSign", "false")
    (bench.repo.path / "staged.txt").write_text("prêt à committer\n", encoding="utf-8")
    bench.repo.git("add", "staged.txt")
    for command in commands[:-1]:
        program, *args = shlex.split(command)
        assert program == "git"
        bench.repo.git(*args)
    assert bench.repo.changed_files(BRANCH) == [
        "docs/historique-modeles.md",
        "metrics-history.jsonl",
        "models.lock.json",
    ]
    assert bench.repo.remote_git("rev-parse", BRANCH) == bench.repo.git("rev-parse", BRANCH)
    assert bench.repo.status() == ["A  staged.txt"]


def test_a_pull_request_failure_names_the_pushed_branch(bench, gh_fake, outcome, publish, propose):
    published = publish(outcome("classic"), outcome("bert"))
    gh_fake.failures["pr"] = pullrequest.PullRequestError("authentification refusée")

    with pytest.raises(retrain.RetrainError) as error:
        propose(published)

    assert "authentification refusée" in str(error.value)
    assert f"\n  gh pr create --base main --head {BRANCH}" in str(error.value)
    assert BRANCH in bench.repo.remote_branches()
