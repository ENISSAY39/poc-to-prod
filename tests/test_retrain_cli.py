"""`tag-suggest-retrain` (ADR-0016) : entraîner, comparer aux modèles publiés, décider, et les options.

Le seam est le point d'entrée de la commande (`retrain.main`), sur un petit dataset préparé dans
`tmp_path`, avec le vrai modèle classique, le plus souvent seul (`--models classic`) : ce qui est comparé
et décidé pour DistilBERT est dans `test_retrain_models.py`, les parcours complets avec les deux modèles
dans `test_retrain_publish.py`, avec la publication et la PR. Le Hub, `gh` et Git sont remplacés ou isolés
comme le dit `retrain_support.py`. Le processus de mesure de la mémoire est remplacé aussi, sauf dans le
test qui le vise : un vrai sous-processus coûte quelques secondes.

Un modèle refusé seul ne laisse aucune ligne dans l'historique : pour en lire une, `--force`, qui note le
même refus (`decision` reste `refused`, `forced` vaut `true`).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from retrain_support import (
    DATASET_REVISION,
    NEW_DATASET_REVISION,
    PULL_REQUEST_URL,
    VOCABULARY,
    WEIGHTS_REVISION,
    make_posts,
    publish_classic_that_knows,
    publish_same_classic,
    publish_weak_classic,
)

from tag_suggest import acceptance, dataset_hub, hub, metrics, prepare, retrain
from tag_suggest.models import load_artifact
from tag_suggest.models.artifact import read_manifest


def evaluate(artifact: Path, posts: pd.DataFrame) -> dict[str, float]:
    """Les métriques d'un artefact sur des posts, calculées ici, indépendamment de la commande."""
    suggested = metrics.tags_only(load_artifact(artifact).suggest(posts["title"].tolist(), 3))
    return metrics.evaluate(posts["tags"].tolist(), suggested, VOCABULARY, 3)


# --- accepter ou refuser ------------------------------------------------------------------------


def test_a_better_model_is_accepted(bench, hub_fake, dataset, capsys):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    (line,) = bench.history_lines()
    assert (line["model"], line["decision"], line["forced"]) == ("classic", "accepted", False)
    assert "accepté" in capsys.readouterr().out


def test_a_model_no_better_than_the_published_one_is_refused_with_its_reason(
    bench, hub_fake, dataset, tmp_path, capsys
):
    publish_same_classic(hub_fake, tmp_path, dataset)

    bench.run()

    assert hub_fake.uploads == []
    assert "décision : refusé (F1 micro récent +0.0000 : il doit progresser strictement" in (
        capsys.readouterr().out
    )


def test_only_the_requested_model_is_retrained_and_the_published_bert_is_left_alone(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)
    (hub_fake.published / "bert").mkdir()  # un BERT publié que la commande ne doit pas évaluer
    (hub_fake.published / "bert" / "manifest.json").write_text("illisible", encoding="utf-8")

    bench.run(models=["classic"])

    assert [line["model"] for line in bench.history_lines()] == ["classic"]  # une ligne par modèle réentraîné
    assert not (bench.work_dir / "published" / "bert").exists()
    assert not (bench.work_dir / "candidates" / "bert").exists()
    assert hub_fake.tree["bert/manifest.json"] == b"illisible"


def test_the_published_models_are_fetched_at_the_pinned_revision_without_a_token(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    to_compare, *for_the_publication = hub_fake.downloads
    assert to_compare["allow_patterns"] == ["classic/*"]
    # Ni lab1/artifacts, ni le dossier courant.
    assert Path(to_compare["local_dir"]).is_relative_to(bench.work_dir)
    assert for_the_publication  # l'autre modèle, que le commit garde tel qu'il est épinglé
    for call in hub_fake.downloads:
        assert (call["repo_id"], call["revision"]) == ("someone/models", WEIGHTS_REVISION)
        assert not call.get("token")


# --- quels modèles ---------------------------------------------------------------------------------


@pytest.fixture
def requested(bench, hub_fake, dataset, monkeypatch):
    """Ce que la commande demande à `retrain_models`, sans rien entraîner."""
    publish_weak_classic(hub_fake, dataset)
    calls = []

    class Asked(Exception):
        pass

    def record(dataset, **options):
        calls.append(options)
        raise Asked

    def run(*args, **options) -> dict:
        monkeypatch.setattr(retrain, "retrain_models", record)
        with pytest.raises(Asked):
            bench.run(*args, **options)
        return calls[-1]

    return run


def test_both_models_are_retrained_by_default(requested, bench, hub_fake):
    options = requested(models=None)

    assert tuple(options["models"]) == ("classic", "bert")
    assert options["checkpoints_dir"] == bench.work_dir / "checkpoints"  # pas checkpoints/ du dépôt
    assert hub_fake.downloads[0]["allow_patterns"] == ["classic/*", "bert/*"]


def test_bert_alone_still_needs_the_published_classic_model_as_a_reference(requested, hub_fake):
    options = requested(models=["bert"])

    assert options["models"] == ["bert"]
    assert hub_fake.downloads[0]["allow_patterns"] == ["classic/*", "bert/*"]


def test_a_model_given_twice_is_downloaded_once(requested, hub_fake):
    requested(models=["bert", "classic", "bert"])

    assert hub_fake.downloads[0]["allow_patterns"] == ["classic/*", "bert/*"]


def test_an_unknown_model_is_an_argument_error(bench, hub_fake, capsys):
    with pytest.raises(SystemExit) as stop:
        bench.run(models=["gpt"])

    assert stop.value.code == 2
    assert "gpt" in capsys.readouterr().err
    assert hub_fake.downloads == []


# --- ce qui est mesuré et écrit ---------------------------------------------------------------


def test_the_history_line_records_both_tests_for_the_old_and_the_new_model(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    (line,) = bench.history_lines()
    old, new = bench.work_dir / "published" / "classic", bench.candidate
    assert line["old"]["historical_test"] == pytest.approx(evaluate(old, dataset.test))
    assert line["old"]["recent_test"] == pytest.approx(evaluate(old, dataset.recent))
    assert line["new"]["historical_test"] == pytest.approx(evaluate(new, dataset.test))
    assert line["new"]["recent_test"] == pytest.approx(evaluate(new, dataset.recent))
    assert set(line["new"]["recent_test"]) == {"precision@3", "recall@3", "f1_micro", "f1_macro"}
    assert line["n_test"] == {"historical": len(dataset.test), "recent": len(dataset.recent)}


def test_the_history_line_says_when_on_which_code_and_on_which_data(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    (line,) = bench.history_lines()
    assert line["date"][:2] == "20" and "T" in line["date"]  # ISO 8601
    assert line["commit"] == read_manifest(bench.candidate).git_commit
    assert line["data"] == {
        "revision": dataset.revision,
        # Préparé ici, ni téléchargé ni vérifié : rien ne dit qu'il est celui épinglé.
        "hub_revision": None,
        "newest_post": "2026-03-01",  # le post daté le plus récent : la date des données
    }
    assert bench.pinned()["dataset_revision"] == DATASET_REVISION  # l'épinglage, lui, ne bouge pas
    assert line["baseline_revision"] == WEIGHTS_REVISION  # le modèle publié auquel on a comparé
    assert line["published_revision"] == hub_fake.head  # accepté : publié, la révision obtenue est notée
    assert line["reason"]


def test_the_new_artifact_is_complete_and_noted_with_its_data_revision(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    directory = bench.candidate
    assert load_artifact(directory).vocabulary == dataset.vocabulary
    assert read_manifest(directory).data_revision == dataset.revision
    assert json.loads((directory / "test_post_ids.json").read_text(encoding="utf-8")) == sorted(
        int(i) for i in dataset.test["post_id"]
    )


def test_metrics_json_keeps_its_keys_for_the_historical_test_and_adds_the_recent_test_apart(
    bench, hub_fake, dataset
):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    saved = json.loads((bench.candidate / "metrics.json").read_text(encoding="utf-8"))
    historical = evaluate(bench.candidate, dataset.test)
    assert {key: saved[key] for key in historical} == pytest.approx(historical)  # les clés actuelles
    assert {"C", "coverage", "vocabulary_size", "seed", "data_revision", "n_train", "n_val"} <= set(saved)
    assert saved["n_test"] == len(dataset.test)
    recent = {**evaluate(bench.candidate, dataset.recent), "n_test": len(dataset.recent)}
    assert saved["recent_test"] == pytest.approx(recent)


# --- mémoire du modèle classique --------------------------------------------------------------


def test_the_classic_memory_is_measured_on_the_new_artifact_with_a_thousand_titles(
    bench, hub_fake, dataset, memory_fake
):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    ((artifact, titles),) = memory_fake.calls
    assert artifact == bench.candidate
    assert len(titles) == 1000  # le dataset en a moins : ses titres sont répétés
    assert set(titles) <= set(dataset.train["title"]) | set(dataset.val["title"]) | set(
        dataset.test["title"]
    ) | set(dataset.recent["title"])
    (line,) = bench.history_lines()
    assert line["memory_peak_mb"] == 150.0


def test_a_classic_model_over_the_memory_limit_is_refused_even_though_it_is_better(
    bench, hub_fake, dataset, memory_fake, capsys
):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.peak_mb = 350.0

    bench.run()

    assert "décision : refusé (pic mémoire 350 Mo au-delà de la limite de 300 Mo)" in capsys.readouterr().out
    assert hub_fake.uploads == []
    old, new = (
        evaluate(artifact, dataset.recent)
        for artifact in (bench.work_dir / "published" / "classic", bench.candidate)
    )
    assert new["f1_micro"] > old["f1_micro"]


def test_the_memory_limit_can_be_changed_from_the_command_line(bench, hub_fake, dataset, memory_fake):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.peak_mb = 350.0

    bench.run("--memory-limit-mb", "classic=400")

    assert bench.history_lines()[0]["decision"] == "accepted"


def test_each_model_can_be_given_its_memory_limit(requested):
    options = requested("--memory-limit-mb", "bert=250.5", "--memory-limit-mb", "classic=280")

    assert options["memory_limits_mb"] == {"classic": 280, "bert": 250.5}


@pytest.mark.parametrize(
    "value", ["400", "bert", "gpt=400", "bert=beaucoup", "bert=0", "bert=-1", "bert=nan"]
)
def test_a_wrong_memory_limit_is_an_argument_error(bench, hub_fake, capsys, value):
    with pytest.raises(SystemExit) as stop:
        bench.run("--memory-limit-mb", value)

    assert stop.value.code == 2
    message = capsys.readouterr().err
    assert repr(value) in message and "MODELE=N" in message
    assert hub_fake.downloads == []


def test_a_memory_that_could_not_be_measured_refuses_the_model_instead_of_letting_it_through(
    bench, hub_fake, dataset, memory_fake, capsys
):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.error = "le processus de mesure a échoué"

    bench.run()

    assert hub_fake.uploads == []
    assert "décision : refusé (mémoire non mesurée" in capsys.readouterr().out

    bench.run("--force")

    (line,) = bench.history_lines()
    assert (line["decision"], line["forced"]) == ("refused", True)
    assert "le processus de mesure a échoué" in line["reason"]
    assert line["memory_peak_mb"] is None


def test_the_memory_is_really_measured_in_a_fresh_process_by_default(bench, hub_fake, dataset, memory_fake):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.use_the_real_process()

    bench.run()

    (line,) = bench.history_lines()
    # sklearn chargé, sous la limite
    assert 20 < line["memory_peak_mb"] < acceptance.MEMORY_LIMITS_MB["classic"]
    assert line["decision"] == "accepted"


# --- cas limites du dataset et de l'épinglage ---------------------------------------------------


def test_a_dataset_without_recent_test_gives_a_refusal_that_says_why(
    bench, hub_fake, dataset, tmp_path, capsys
):
    posts, historical, _ = make_posts()
    posts = posts[posts["source"] == "lab1"]  # pas de post récent : le dataset n'a pas de test récent
    smaller = prepare.prepare_dataset(posts, historical, seed=5, min_tag_examples=5)
    prepare.write_dataset(smaller, bench.dataset_dir)
    publish_weak_classic(hub_fake, dataset)

    bench.run("--force")

    (line,) = bench.history_lines()
    assert (line["decision"], line["forced"]) == ("refused", True)
    assert "pas de test récent" in line["reason"]
    assert line["old"]["recent_test"] is None and line["new"]["recent_test"] is None
    assert "recent_test" not in json.loads((bench.candidate / "metrics.json").read_text("utf-8"))
    assert "pas de test récent" in capsys.readouterr().out


def test_it_works_while_the_dataset_is_not_pinned_on_the_hub_yet(bench, hub_fake, dataset):
    bench.set_lock(dataset_revision=None)
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    (line,) = bench.history_lines()
    assert line["data"] == {"revision": dataset.revision, "hub_revision": None, "newest_post": "2026-03-01"}


def test_without_a_pinned_weights_revision_it_stops_before_training(bench, hub_fake, dataset):
    bench.set_lock(revision=None)
    publish_weak_classic(hub_fake, dataset)

    with pytest.raises(SystemExit, match="aucune révision épinglée"):
        bench.run()

    assert not bench.candidate.exists()
    assert not bench.history.exists()


def test_a_missing_dataset_is_an_explicit_error(bench, hub_fake, dataset):
    shutil.rmtree(bench.dataset_dir)

    with pytest.raises(SystemExit, match="tag-suggest-prepare"):
        bench.run()

    assert hub_fake.downloads == []  # rien n'a été téléchargé pour rien


def test_a_dataset_with_the_old_fixed_vocabulary_is_refused_before_anything(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)
    path = bench.dataset_dir / "dataset.json"
    manifest = json.loads(path.read_bytes())
    manifest["format_version"] = 2  # préparé avant l'ADR-0017
    del manifest["min_tag_examples"], manifest["excluded_tags"]
    path.write_bytes(json.dumps(manifest).encode("utf-8"))

    with pytest.raises(SystemExit, match="vocabulaire fixe"):
        bench.run()

    assert hub_fake.downloads == [] and not bench.candidate.exists()


# --- un modèle publié au vocabulaire différent (ADR-0017) ------------------------------------------


def evaluate_among(artifact: Path, posts: pd.DataFrame, tags: list[str]) -> dict[str, float]:
    """Les métriques d'un artefact quand seuls `tags` comptent, calculées ici."""
    suggester = load_artifact(artifact)
    rankings = suggester.suggest(posts["title"].tolist(), len(suggester.vocabulary))
    kept = [
        ([tag for tag in truth if tag in tags], [tag for tag, _ in ranking if tag in tags][:3])
        for truth, ranking in zip(posts["tags"], rankings, strict=True)
    ]
    kept = [(truth, suggested) for truth, suggested in kept if truth]
    return metrics.evaluate([truth for truth, _ in kept], [s for _, s in kept], tags, 3)


def test_a_published_model_that_knows_fewer_tags_is_judged_on_the_same_posts_and_answers(
    bench, hub_fake, dataset, capsys
):
    publish_classic_that_knows(hub_fake, ["python", "java"])

    bench.run()

    (line,) = bench.history_lines()
    old = bench.work_dir / "published" / "classic"
    # Mêmes posts, mêmes bonnes réponses (le vocabulaire du dataset) pour les deux modèles.
    assert line["old"]["historical_test"] == pytest.approx(evaluate(old, dataset.test))
    assert line["new"]["historical_test"] == pytest.approx(evaluate(bench.candidate, dataset.test))
    assert line["old"]["historical_test"]["recall@3"] < line["new"]["historical_test"]["recall@3"]
    assert line["vocabulary"] == {"old": 2, "new": 6, "min_tag_examples": 5, "lost": []}
    assert line["decision"] == "accepted"
    output = capsys.readouterr().out
    assert "2 tags (publié) -> 6 tags (nouveau)" in output
    assert "à titre informatif, sur les seuls 2 tags du modèle publié" in output


def test_the_scores_on_the_tags_of_the_published_model_are_recorded_for_information(bench, hub_fake, dataset):
    publish_classic_that_knows(hub_fake, ["python", "java"])

    bench.run()

    (line,) = bench.history_lines()
    restricted = line["restricted_to_published_tags"]
    old = bench.work_dir / "published" / "classic"
    shared = [tag for tag in dataset.vocabulary if tag in ("python", "java")]
    assert restricted["tags"] == 2
    assert restricted["n_test"] == {"historical": 6, "recent": 4}  # les seuls posts python ou java
    for side, artifact in (("old", old), ("new", bench.candidate)):
        for name, posts in (("historical_test", dataset.test), ("recent_test", dataset.recent)):
            assert restricted[side][name] == pytest.approx(evaluate_among(artifact, posts, shared))


def test_the_tags_of_the_published_model_that_the_new_one_drops_are_listed(bench, hub_fake, dataset, capsys):
    publish_classic_that_knows(hub_fake, ["python", "cobol"])

    bench.run()

    (line,) = bench.history_lines()
    assert line["vocabulary"]["lost"] == ["cobol"]
    assert line["restricted_to_published_tags"]["tags"] == 1
    assert "absent(s) du nouveau : cobol" in capsys.readouterr().out


def test_with_the_same_tags_there_is_no_restricted_score(bench, hub_fake, dataset, capsys):
    publish_weak_classic(hub_fake, dataset)  # les mêmes six tags, dans un autre ordre

    bench.run()

    (line,) = bench.history_lines()
    assert line["restricted_to_published_tags"] is None
    assert "à titre informatif" not in capsys.readouterr().out


# --- le dataset du Hub et sa révision --------------------------------------------------------------


def other_dataset(directory: Path) -> Path:
    """Un autre dataset valide que celui des tests : un autre découpage des mêmes posts."""
    posts, historical, recent = make_posts()
    prepare.write_dataset(
        prepare.prepare_dataset(posts, historical, seed=6, recent_test_ids=recent, min_tag_examples=5),
        directory,
    )
    return directory


def test_the_dataset_can_be_downloaded_from_the_hub_first(
    bench, hub_fake, dataset_hub_fake, dataset, tmp_path
):
    publish_weak_classic(hub_fake, dataset)
    dataset_hub_fake.publish(bench.dataset_dir, DATASET_REVISION)  # celle qui est épinglée
    other_dataset(bench.dataset_dir)

    bench.run("--download-dataset")

    (line,) = bench.history_lines()
    assert (line["data"]["revision"], line["data"]["hub_revision"]) == (dataset.revision, DATASET_REVISION)
    assert line["decision"] == "accepted"
    assert bench.pinned()["dataset_revision"] == DATASET_REVISION


@pytest.mark.parametrize("downloaded", [True, False])
def test_the_dataset_revision_of_the_run_is_noted_and_pinned_with_the_weights(
    bench, hub_fake, gh_fake, dataset_hub_fake, dataset, downloaded
):
    publish_weak_classic(hub_fake, dataset)
    dataset_hub_fake.publish(bench.dataset_dir, NEW_DATASET_REVISION)
    if downloaded:
        other_dataset(bench.dataset_dir)  # remplacé par celui de la révision demandée

    bench.run("--dataset-revision", NEW_DATASET_REVISION, *(["--download-dataset"] if downloaded else []))

    (line,) = bench.history_lines()
    assert (line["data"]["revision"], line["data"]["hub_revision"]) == (
        dataset.revision,
        NEW_DATASET_REVISION,
    )
    committed = json.loads(bench.repo.git("show", "HEAD:models.lock.json"))
    assert (committed["revision"], committed["dataset_revision"]) == (hub_fake.head, NEW_DATASET_REVISION)
    assert NEW_DATASET_REVISION in gh_fake.pull_requests[0]["stdin"]


def test_a_dataset_revision_that_holds_other_data_is_refused_before_training(
    bench, hub_fake, dataset_hub_fake, dataset, tmp_path
):
    publish_weak_classic(hub_fake, dataset)
    dataset_hub_fake.publish(other_dataset(tmp_path / "other"), NEW_DATASET_REVISION)

    with pytest.raises(SystemExit, match="contient d'autres données"):
        bench.run("--dataset-revision", NEW_DATASET_REVISION)

    assert hub_fake.downloads == [] and hub_fake.uploads == []
    assert not bench.work_dir.exists()
    assert bench.repo.status() == []


def test_a_download_that_leaves_the_old_dataset_does_not_pin_the_wanted_revision(
    bench, hub_fake, dataset_hub_fake, dataset, tmp_path, monkeypatch
):
    publish_weak_classic(hub_fake, dataset)
    dataset_hub_fake.publish(other_dataset(tmp_path / "other"), NEW_DATASET_REVISION)
    fetch = dataset_hub_fake.snapshot_download

    def unreachable_once(**kwargs):  # la vraie fonction rend alors le dossier tel qu'il est, sans erreur
        monkeypatch.setattr(dataset_hub, "snapshot_download", fetch)
        return kwargs["local_dir"]

    monkeypatch.setattr(dataset_hub, "snapshot_download", unreachable_once)

    with pytest.raises(SystemExit, match="contient d'autres données"):
        bench.run("--download-dataset", "--dataset-revision", NEW_DATASET_REVISION)

    assert not bench.work_dir.exists()


@pytest.mark.parametrize("revision", ["main", NEW_DATASET_REVISION[:8], "", NEW_DATASET_REVISION + "0"])
def test_only_a_full_commit_can_be_a_dataset_revision(bench, hub_fake, capsys, revision):
    with pytest.raises(SystemExit) as stop:
        bench.run("--dataset-revision", revision)

    assert stop.value.code == 2
    assert "40 caractères hexadécimaux" in capsys.readouterr().err
    assert hub_fake.downloads == []


def test_a_dataset_revision_in_capitals_is_the_same_commit(bench, hub_fake, dataset_hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)
    dataset_hub_fake.publish(bench.dataset_dir, NEW_DATASET_REVISION)

    bench.run("--dataset-revision", NEW_DATASET_REVISION.upper())

    assert bench.history_lines()[0]["data"]["hub_revision"] == NEW_DATASET_REVISION
    assert bench.pinned()["dataset_revision"] == NEW_DATASET_REVISION


def test_a_trial_without_a_token_says_the_dataset_revision_is_not_verified(
    bench, hub_fake, dataset_hub_fake, dataset, monkeypatch, capsys
):
    publish_weak_classic(hub_fake, dataset)
    monkeypatch.setattr(hub, "get_token", lambda: None)
    dataset_hub_fake.token = None

    bench.run("--no-publish", "--dataset-revision", NEW_DATASET_REVISION)

    assert f"révision {NEW_DATASET_REVISION} du dataset non vérifiée" in capsys.readouterr().out
    assert bench.candidate.is_dir()


def test_a_trial_with_a_token_verifies_the_dataset_revision(
    bench, hub_fake, dataset_hub_fake, dataset, tmp_path
):
    dataset_hub_fake.publish(other_dataset(tmp_path / "other"), NEW_DATASET_REVISION)

    with pytest.raises(SystemExit, match="contient d'autres données"):
        bench.run("--no-publish", "--dataset-revision", NEW_DATASET_REVISION)


# --- le résumé (`--summary`) -------------------------------------------------------------------------


@pytest.fixture
def summary(tmp_path) -> Path:
    path = tmp_path / "summary.md"
    path.write_bytes("Une étape précédente".encode())  # le fichier n'est pas à la commande seule
    return path


def test_the_summary_of_a_publication_has_the_tables_and_the_pull_request(
    bench, hub_fake, dataset, summary, capsys
):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--summary", str(summary))

    content = summary.read_bytes().decode("utf-8")
    assert content.startswith("Une étape précédente\n## Réentraînement des modèles\n\nÀ publier : modèle ")
    assert content.endswith(f"\nPR : {PULL_REQUEST_URL}\n")
    assert "\r" not in content
    (line,) = bench.history_lines()
    assert f"**Décision : accepté.** {line['reason']}" in content
    for side in ("old", "new"):
        assert f"{line[side]['recent_test']['f1_micro']:.4f}" in content
    # Le résumé d'un repo public, comme ses logs, ne montre aucun titre du dataset.
    titles = [
        title for part in (dataset.train, dataset.val, dataset.test, dataset.recent) for title in part.title
    ]
    printed = capsys.readouterr().out
    assert not any(title in text for title in titles for text in (content, printed))


def test_the_summary_is_written_when_everything_is_refused(bench, hub_fake, dataset, summary, tmp_path):
    publish_same_classic(hub_fake, tmp_path, dataset)

    bench.run("--summary", str(summary))

    content = summary.read_text(encoding="utf-8")
    assert "Aucun modèle accepté" in content
    assert "**Décision : refusé.** F1 micro récent +0.0000" in content
    assert "PR :" not in content


def test_the_summary_of_a_trial_says_nothing_was_published(bench, hub_fake, dataset, summary):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--summary", str(summary), "--no-publish")

    content = summary.read_text(encoding="utf-8")
    assert "Essai (--no-publish) : rien n'a été publié" in content
    assert "**Décision : accepté.**" in content


def test_the_tables_of_the_summary_survive_a_failed_publication(bench, hub_fake, dataset, summary):
    publish_weak_classic(hub_fake, dataset)
    hub_fake.failure = ConnectionError("réseau coupé")

    with pytest.raises(SystemExit, match="réseau coupé"):
        bench.run("--summary", str(summary))

    content = summary.read_text(encoding="utf-8")
    assert "**Décision : accepté.**" in content
    assert "PR :" not in content


def test_a_summary_that_cannot_be_written_does_not_stop_the_publication(
    bench, hub_fake, gh_fake, dataset, tmp_path, capsys
):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--summary", str(tmp_path / "missing" / "summary.md"))

    assert "le résumé n'a pas pu être écrit" in capsys.readouterr().out
    assert bench.pinned()["revision"] == hub_fake.head
    assert len(gh_fake.pull_requests) == 1


# --- l'historique ne se réécrit pas ---------------------------------------------------------------


def test_a_second_retraining_appends_to_the_history_without_touching_the_first_lines(
    bench, hub_fake, dataset
):
    publish_weak_classic(hub_fake, dataset)
    bench.run()
    bench.repo.merge(bench.repo.branch())
    first = bench.history.read_bytes()

    bench.run("--force")  # les mêmes données : aucun progrès

    second = bench.history.read_bytes()
    assert second.startswith(first)
    assert len(bench.history_lines()) == 2
    assert b"\r" not in second
