"""`tag-suggest-retrain` (ADR-0016) : entraîner, comparer au modèle publié, décider.

Seul le modèle classique est réentraîné : BERT n'est pas servi en production (ADR-0014), son
entraînement et sa reprise restent ceux de `tag-suggest-train` (`test_bert_checkpoints.py`).

Le seam est le point d'entrée de la commande (`retrain.main`), sur un petit dataset préparé dans
`tmp_path`, avec le vrai modèle classique. Le Hub, `gh` et Git sont remplacés ou isolés comme le dit
`retrain_support.py` ; la publication et la PR ont leurs tests dans `test_retrain_publish.py`. Le
processus de mesure de la mémoire est remplacé aussi, sauf dans le test qui le vise : un vrai
sous-processus coûte quelques secondes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from retrain_support import (
    DATASET_REVISION,
    VOCABULARY,
    WEIGHTS_REVISION,
    make_posts,
    publish_same_classic,
    publish_weak_classic,
    title,
)

from tag_suggest import acceptance, dataset_hub, metrics, prepare
from tag_suggest.models import load_artifact
from tag_suggest.models.artifact import read_manifest
from tag_suggest.models.classic import ClassicSuggester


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

    (line,) = bench.history_lines()
    assert line["decision"] == "refused"
    assert line["published_revision"] is None
    assert "récent" in line["reason"]
    output = capsys.readouterr().out
    assert "refusé" in output
    assert line["reason"] in output


def test_only_the_classic_model_is_retrained_and_the_published_bert_is_left_alone(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)
    (hub_fake.published / "bert").mkdir()  # un BERT publié que la commande ne doit ni télécharger ni évaluer

    bench.run()

    (call,) = hub_fake.downloads
    assert call["allow_patterns"] == ["classic/*"]
    assert [line["model"] for line in bench.history_lines()] == ["classic"]  # une ligne par modèle réentraîné
    assert not (bench.work_dir / "published" / "bert").exists()
    assert not (bench.work_dir / "candidates" / "bert").exists()


def test_the_published_models_are_fetched_at_the_pinned_revision_without_a_token(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    (call,) = hub_fake.downloads
    assert call["repo_id"] == "someone/models"
    assert call["revision"] == WEIGHTS_REVISION
    assert call["allow_patterns"] == ["classic/*"]
    assert not call.get("token")
    assert Path(call["local_dir"]).is_relative_to(bench.work_dir)  # ni lab1/artifacts, ni le dossier courant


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
        "hub_revision": DATASET_REVISION,
        "newest_post": "2026-03-01",  # le post daté le plus récent : la date des données
    }
    assert line["baseline_revision"] == WEIGHTS_REVISION  # le modèle publié auquel on a comparé
    assert line["published_revision"] == hub_fake.head  # accepté : publié, la révision obtenue est notée
    assert line["reason"]


def test_the_new_artifact_is_complete_and_noted_with_its_data_revision(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    directory = bench.candidate
    assert load_artifact(directory).vocabulary == VOCABULARY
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
    bench, hub_fake, dataset, memory_fake
):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.peak_mb = 350.0

    bench.run()

    (line,) = bench.history_lines()
    assert line["decision"] == "refused"
    assert "mémoire" in line["reason"]
    assert line["new"]["recent_test"]["f1_micro"] > line["old"]["recent_test"]["f1_micro"]


def test_the_memory_limit_can_be_changed_from_the_command_line(bench, hub_fake, dataset, memory_fake):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.peak_mb = 350.0

    bench.run("--memory-limit-mb", "400")

    assert bench.history_lines()[0]["decision"] == "accepted"


def test_a_memory_that_could_not_be_measured_refuses_the_model_instead_of_letting_it_through(
    bench, hub_fake, dataset, memory_fake
):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.error = "le processus de mesure a échoué"

    bench.run()

    (line,) = bench.history_lines()
    assert line["decision"] == "refused"
    assert "le processus de mesure a échoué" in line["reason"]
    assert line["memory_peak_mb"] is None


def test_the_memory_is_really_measured_in_a_fresh_process_by_default(bench, hub_fake, dataset, memory_fake):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.use_the_real_process()

    bench.run()

    (line,) = bench.history_lines()
    assert 20 < line["memory_peak_mb"] < acceptance.MEMORY_LIMIT_MB  # sklearn chargé, sous la limite
    assert line["decision"] == "accepted"


# --- cas limites du dataset et de l'épinglage ---------------------------------------------------


def test_a_dataset_without_recent_test_gives_a_refusal_that_says_why(
    bench, hub_fake, dataset, tmp_path, capsys
):
    posts, historical, _ = make_posts()
    posts = posts[posts["source"] == "lab1"]  # pas de post récent : le dataset n'a pas de test récent
    prepare.write_dataset(prepare.prepare_dataset(posts, VOCABULARY, historical, seed=5), bench.dataset_dir)
    publish_weak_classic(hub_fake, dataset)

    bench.run()

    (line,) = bench.history_lines()
    assert line["decision"] == "refused"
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


def test_a_published_model_with_another_vocabulary_is_refused_before_training(bench, hub_fake, dataset):
    other = ClassicSuggester(["python", "java"], C_grid=(1,))
    titles = [title("python", 1), title("java", 1)]
    tags = [["python"], ["java"]]
    other.fit(titles, tags, titles, tags).save(hub_fake.published / "classic")

    with pytest.raises(SystemExit, match="mêmes tags"):
        bench.run()

    assert not bench.candidate.exists()
    assert not bench.history.exists()


def test_the_dataset_can_be_downloaded_from_the_hub_first(bench, hub_fake, dataset, monkeypatch):
    publish_weak_classic(hub_fake, dataset)
    downloads = []
    monkeypatch.setattr(dataset_hub, "download", lambda dest, pin_path: downloads.append((dest, pin_path)))

    bench.run("--download-dataset")

    assert downloads == [(bench.dataset_dir, bench.lock)]
    assert bench.history_lines()[0]["decision"] == "accepted"


# --- l'historique ne se réécrit pas ---------------------------------------------------------------


def test_a_second_retraining_appends_to_the_history_without_touching_the_first_lines(
    bench, hub_fake, dataset, tmp_path
):
    publish_same_classic(hub_fake, tmp_path, dataset)
    bench.run()  # refusé : la ligne reste dans le fichier local
    bench.repo.commit_all("Keep the refusal line")  # que le mainteneur committe quand il veut
    first = bench.history.read_bytes()

    bench.run()

    second = bench.history.read_bytes()
    assert second.startswith(first)
    assert len(bench.history_lines()) == 2
    assert b"\r" not in second
