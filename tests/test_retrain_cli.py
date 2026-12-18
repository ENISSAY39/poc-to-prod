"""`tag-suggest-retrain` (ADR-0016) : entraîner, comparer au modèle publié, décider, sans rien publier.

Le seam est le point d'entrée de la commande (`retrain.main`), sur un petit dataset préparé dans
`tmp_path`, avec le vrai modèle classique et le BERT minuscule de `tiny_bert.py` (CPU, sans
téléchargement). Le Hub est remplacé par des enregistreurs : `snapshot_download` copie des « modèles
publiés » préparés par le test, `upload_folder` est interdit (rien ne doit être publié, c'est le
ticket suivant). Le processus de mesure de la mémoire est remplacé aussi, sauf dans les tests qui le
visent : un vrai sous-processus coûte quelques secondes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import torch
from tiny_bert import save_tiny_bert

from tag_suggest import acceptance, dataset_hub, hub, memory, metrics, prepare
from tag_suggest.cli import retrain as retrain_cli
from tag_suggest.cli import train as train_cli
from tag_suggest.models import bert as bert_module
from tag_suggest.models import load_artifact
from tag_suggest.models.artifact import read_manifest
from tag_suggest.models.bert import BertSuggester, Hyperparameters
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
BERT_OPTIONS = ["--bert-max-epochs", "3"]  # le BERT minuscule : trois epochs suffisent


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
            rows.append((post_id, "2026-03-01T00:00:00+00:00", title(tag, 100 + i), [tag], "api"))
            recent.append(post_id)
    return pd.DataFrame(rows, columns=prepare.COLUMNS), historical, recent


@pytest.fixture
def dataset(tmp_path):
    posts, historical, recent = make_posts()
    prepared = prepare.prepare_dataset(posts, VOCABULARY, historical, seed=5, recent_test_ids=recent)
    prepare.write_dataset(prepared, tmp_path / "dataset")
    return prepared


@pytest.fixture
def tiny_pretrained(tmp_path):
    save_tiny_bert(tmp_path / "tiny" / "bert", VOCABULARY)
    return tmp_path / "tiny" / "bert"


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(bert_module, "_device", lambda: torch.device("cpu"))


def write_lock(path: Path, revision=WEIGHTS_REVISION, dataset_revision=DATASET_REVISION) -> Path:
    path.write_text(
        json.dumps(
            {
                "repo_id": "someone/models",
                "revision": revision,
                "dataset_repo_id": "someone/data",
                "dataset_revision": dataset_revision,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def hub_fake(tmp_path, monkeypatch):
    """Le Hub remplacé : `published` est ce qu'il sert, `downloads` ce qu'on lui demande."""
    published = tmp_path / "hub" / "published"
    published.mkdir(parents=True)
    downloads, uploads = [], []

    def snapshot_download(**kwargs):
        downloads.append(kwargs)
        for pattern in kwargs["allow_patterns"]:
            name = pattern.split("/")[0]
            shutil.copytree(published / name, Path(kwargs["local_dir"]) / name, dirs_exist_ok=True)
        return kwargs["local_dir"]

    def forbidden(**kwargs):
        uploads.append(kwargs)
        raise AssertionError("rien ne doit être publié par ce ticket")

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(hub, "upload_folder", forbidden)
    monkeypatch.setattr(dataset_hub, "upload_folder", forbidden)
    return type("HubFake", (), {"published": published, "downloads": downloads, "uploads": uploads})


def publish_weak_classic(hub_fake, dataset) -> None:
    """Un modèle classique publié qui apprend les mauvais tags (chaque tag est décalé d'un cran)."""
    next_tag = {tag: VOCABULARY[(i + 1) % len(VOCABULARY)] for i, tag in enumerate(VOCABULARY)}
    shifted = [[next_tag[tags[0]]] for tags in dataset.train["tags"]]
    ClassicSuggester(VOCABULARY, C_grid=(1,)).fit(
        dataset.train["title"].tolist(), shifted, dataset.val["title"].tolist(), dataset.val["tags"].tolist()
    ).save(hub_fake.published / "classic", data_revision="sha256:old-data")


def publish_same_classic(hub_fake, tmp_path, dataset) -> None:
    """Un modèle classique publié entraîné comme le nouveau : exactement les mêmes métriques."""
    output = hub_fake.published / "classic"
    train_cli.main(["--model", "classic", "--dataset", str(tmp_path / "dataset"), "--output", str(output)])


def publish_same_bert(hub_fake, dataset, tiny_pretrained) -> None:
    """Un BERT publié entraîné comme le nouveau (même graine, mêmes données, mêmes réglages)."""
    BertSuggester(
        VOCABULARY, hyperparameters=Hyperparameters(pretrained=str(tiny_pretrained), max_epochs=3)
    ).fit(
        dataset.train["title"].tolist(),
        dataset.train["tags"].tolist(),
        dataset.val["title"].tolist(),
        dataset.val["tags"].tolist(),
    ).save(hub_fake.published / "bert", data_revision="sha256:old-data")


@pytest.fixture
def memory_fake(monkeypatch):
    """Le sous-processus de mesure remplacé : renvoie `peak_mb` et note ce qu'on lui a demandé."""
    calls = []

    class Probe:
        peak_mb = 150.0
        error: str | None = None

    def measure(artifact_dir, titles):
        calls.append((Path(artifact_dir), list(titles)))
        if Probe.error:
            raise memory.MemoryMeasureError(Probe.error)
        return memory.PeakMemory(peak_mb=Probe.peak_mb, titles=len(titles))

    real_measure = memory.measure_peak_memory
    monkeypatch.setattr(memory, "measure_peak_memory", measure)
    Probe.calls = calls
    Probe.use_the_real_process = staticmethod(
        lambda: monkeypatch.setattr(memory, "measure_peak_memory", real_measure)
    )
    return Probe


class Bench:
    """Un réentraînement prêt à lancer : tous les chemins sont dans `tmp_path`."""

    def __init__(self, tmp_path, tiny_pretrained):
        self.tmp_path = tmp_path
        self.dataset_dir = tmp_path / "dataset"
        self.work_dir = tmp_path / "work"
        self.lock = write_lock(tmp_path / "models.lock.json")
        self.history = tmp_path / "metrics-history.jsonl"
        self.checkpoints = tmp_path / "checkpoints"
        self.tiny_pretrained = tiny_pretrained

    def run(self, *extra: str) -> None:
        retrain_cli.main(
            [
                "--dataset", str(self.dataset_dir),
                "--work-dir", str(self.work_dir),
                "--pin-file", str(self.lock),
                "--history", str(self.history),
                "--checkpoints-dir", str(self.checkpoints),
                "--bert-pretrained", str(self.tiny_pretrained),
                *BERT_OPTIONS,
                *extra,
            ]
        )  # fmt: skip

    def candidate(self, model: str) -> Path:
        return self.work_dir / "candidates" / model

    def history_lines(self) -> list[dict]:
        content = self.history.read_bytes().decode("utf-8")
        return [json.loads(line) for line in content.split("\n") if line]


@pytest.fixture
def bench(tmp_path, dataset, tiny_pretrained, hub_fake, memory_fake):
    return Bench(tmp_path, tiny_pretrained)


def evaluate(artifact: Path, posts: pd.DataFrame) -> dict[str, float]:
    """Les métriques d'un artefact sur des posts, calculées ici, indépendamment de la commande."""
    suggested = metrics.tags_only(load_artifact(artifact).suggest(posts["title"].tolist(), 3))
    return metrics.evaluate(posts["tags"].tolist(), suggested, VOCABULARY, 3)


# --- accepter ou refuser, modèle par modèle ---------------------------------------------------


def test_a_better_model_is_accepted_and_nothing_is_published(bench, hub_fake, dataset, capsys):
    publish_weak_classic(hub_fake, dataset)
    lock_before = bench.lock.read_bytes()

    bench.run("--model", "classic")

    (line,) = bench.history_lines()
    assert (line["model"], line["decision"], line["forced"]) == ("classic", "accepted", False)
    assert hub_fake.uploads == []
    assert bench.lock.read_bytes() == lock_before  # la révision épinglée n'a pas bougé
    assert "accepté" in capsys.readouterr().out


def test_a_model_no_better_than_the_published_one_is_refused_with_its_reason(
    bench, hub_fake, dataset, tmp_path, capsys
):
    publish_same_classic(hub_fake, tmp_path, dataset)

    bench.run("--model", "classic")

    (line,) = bench.history_lines()
    assert line["decision"] == "refused"
    assert "récent" in line["reason"]
    output = capsys.readouterr().out
    assert "refusé" in output
    assert line["reason"] in output


def test_each_model_is_accepted_or_refused_separately(bench, hub_fake, dataset, tiny_pretrained, capsys):
    publish_weak_classic(hub_fake, dataset)  # le classique fait mieux que lui : accepté
    publish_same_bert(hub_fake, dataset, tiny_pretrained)  # BERT refait à l'identique : refusé

    bench.run()  # les deux modèles

    decisions = {line["model"]: line["decision"] for line in bench.history_lines()}
    assert decisions == {"classic": "accepted", "bert": "refused"}


def test_the_published_models_are_fetched_at_the_pinned_revision_without_a_token(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--model", "classic")

    (call,) = hub_fake.downloads
    assert call["repo_id"] == "someone/models"
    assert call["revision"] == WEIGHTS_REVISION
    assert call["allow_patterns"] == ["classic/*"]
    assert not call.get("token")
    assert Path(call["local_dir"]).is_relative_to(bench.work_dir)  # ni lab1/artifacts, ni le dossier courant


# --- ce qui est mesuré et écrit ---------------------------------------------------------------


def test_the_history_line_records_both_tests_for_the_old_and_the_new_model(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--model", "classic")

    (line,) = bench.history_lines()
    old, new = bench.work_dir / "published" / "classic", bench.candidate("classic")
    assert line["old"]["historical_test"] == pytest.approx(evaluate(old, dataset.test))
    assert line["old"]["recent_test"] == pytest.approx(evaluate(old, dataset.recent))
    assert line["new"]["historical_test"] == pytest.approx(evaluate(new, dataset.test))
    assert line["new"]["recent_test"] == pytest.approx(evaluate(new, dataset.recent))
    assert set(line["new"]["recent_test"]) == {"precision@3", "recall@3", "f1_micro", "f1_macro"}
    assert line["n_test"] == {"historical": len(dataset.test), "recent": len(dataset.recent)}


def test_the_history_line_says_when_on_which_code_and_on_which_data(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--model", "classic")

    (line,) = bench.history_lines()
    assert line["date"][:2] == "20" and "T" in line["date"]  # ISO 8601
    assert line["commit"] == read_manifest(bench.candidate("classic")).git_commit
    assert line["data"] == {"revision": dataset.revision, "hub_revision": DATASET_REVISION}
    assert line["baseline_revision"] == WEIGHTS_REVISION  # le modèle publié auquel on a comparé
    assert line["published_revision"] is None  # rien n'est publié à ce stade
    assert line["reason"]


def test_the_new_artifact_is_complete_and_noted_with_its_data_revision(bench, hub_fake, dataset):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--model", "classic")

    directory = bench.candidate("classic")
    assert load_artifact(directory).vocabulary == VOCABULARY
    assert read_manifest(directory).data_revision == dataset.revision
    assert json.loads((directory / "test_post_ids.json").read_text(encoding="utf-8")) == sorted(
        int(i) for i in dataset.test["post_id"]
    )


def test_metrics_json_keeps_its_keys_for_the_historical_test_and_adds_the_recent_test_apart(
    bench, hub_fake, dataset
):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--model", "classic")

    saved = json.loads((bench.candidate("classic") / "metrics.json").read_text(encoding="utf-8"))
    historical = evaluate(bench.candidate("classic"), dataset.test)
    assert {key: saved[key] for key in historical} == pytest.approx(historical)  # les clés actuelles
    assert {"C", "coverage", "vocabulary_size", "seed", "data_revision", "n_train", "n_val"} <= set(saved)
    assert saved["n_test"] == len(dataset.test)
    recent = {**evaluate(bench.candidate("classic"), dataset.recent), "n_test": len(dataset.recent)}
    assert saved["recent_test"] == pytest.approx(recent)


# --- mémoire du modèle classique --------------------------------------------------------------


def test_the_classic_memory_is_measured_on_the_new_artifact_with_a_thousand_titles(
    bench, hub_fake, dataset, memory_fake
):
    publish_weak_classic(hub_fake, dataset)

    bench.run("--model", "classic")

    ((artifact, titles),) = memory_fake.calls
    assert artifact == bench.candidate("classic")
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

    bench.run("--model", "classic")

    (line,) = bench.history_lines()
    assert line["decision"] == "refused"
    assert "mémoire" in line["reason"]
    assert line["new"]["recent_test"]["f1_micro"] > line["old"]["recent_test"]["f1_micro"]


def test_the_memory_limit_can_be_changed_from_the_command_line(bench, hub_fake, dataset, memory_fake):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.peak_mb = 350.0

    bench.run("--model", "classic", "--memory-limit-mb", "400")

    assert bench.history_lines()[0]["decision"] == "accepted"


def test_a_memory_that_could_not_be_measured_refuses_the_model_but_not_the_run(
    bench, hub_fake, dataset, memory_fake, tiny_pretrained
):
    publish_weak_classic(hub_fake, dataset)
    publish_same_bert(hub_fake, dataset, tiny_pretrained)
    memory_fake.error = "le processus de mesure a échoué"

    bench.run()

    lines = {line["model"]: line for line in bench.history_lines()}
    assert lines["classic"]["decision"] == "refused"
    assert "le processus de mesure a échoué" in lines["classic"]["reason"]
    assert lines["classic"]["memory_peak_mb"] is None
    assert "bert" in lines  # le réentraînement de BERT a eu lieu quand même


def test_bert_has_no_memory_criterion(bench, hub_fake, dataset, memory_fake, tiny_pretrained):
    publish_same_bert(hub_fake, dataset, tiny_pretrained)

    bench.run("--model", "bert")

    assert memory_fake.calls == []
    assert bench.history_lines()[0]["memory_peak_mb"] is None


def test_the_memory_is_really_measured_in_a_fresh_process_by_default(bench, hub_fake, dataset, memory_fake):
    publish_weak_classic(hub_fake, dataset)
    memory_fake.use_the_real_process()

    bench.run("--model", "classic")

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

    bench.run("--model", "classic")

    (line,) = bench.history_lines()
    assert line["decision"] == "refused"
    assert "pas de test récent" in line["reason"]
    assert line["old"]["recent_test"] is None and line["new"]["recent_test"] is None
    assert "recent_test" not in json.loads((bench.candidate("classic") / "metrics.json").read_text("utf-8"))
    assert "pas de test récent" in capsys.readouterr().out


def test_it_works_while_the_dataset_is_not_pinned_on_the_hub_yet(bench, hub_fake, dataset):
    write_lock(bench.lock, dataset_revision=None)
    publish_weak_classic(hub_fake, dataset)

    bench.run("--model", "classic")

    (line,) = bench.history_lines()
    assert line["data"] == {"revision": dataset.revision, "hub_revision": None}


def test_without_a_pinned_weights_revision_it_stops_before_training(bench, hub_fake, dataset):
    write_lock(bench.lock, revision=None)
    publish_weak_classic(hub_fake, dataset)

    with pytest.raises(SystemExit, match="aucune révision épinglée"):
        bench.run("--model", "classic")

    assert not bench.candidate("classic").exists()
    assert not bench.history.exists()


def test_a_missing_dataset_is_an_explicit_error(bench, hub_fake, dataset):
    shutil.rmtree(bench.dataset_dir)

    with pytest.raises(SystemExit, match="tag-suggest-prepare"):
        bench.run("--model", "classic")

    assert hub_fake.downloads == []  # rien n'a été téléchargé pour rien


def test_a_published_model_with_another_vocabulary_is_refused_before_training(bench, hub_fake, dataset):
    other = ClassicSuggester(["python", "java"], C_grid=(1,))
    titles = [title("python", 1), title("java", 1)]
    tags = [["python"], ["java"]]
    other.fit(titles, tags, titles, tags).save(hub_fake.published / "classic")

    with pytest.raises(SystemExit, match="mêmes tags"):
        bench.run("--model", "classic")

    assert not bench.candidate("classic").exists()
    assert not bench.history.exists()


def test_resume_is_refused_when_only_the_classic_model_is_retrained(bench, hub_fake, dataset):
    with pytest.raises(SystemExit) as exit_info:
        bench.run("--model", "classic", "--resume")

    assert exit_info.value.code == 2


def test_the_dataset_can_be_downloaded_from_the_hub_first(bench, hub_fake, dataset, monkeypatch):
    publish_weak_classic(hub_fake, dataset)
    downloads = []
    monkeypatch.setattr(dataset_hub, "download", lambda dest, pin_path: downloads.append((dest, pin_path)))

    bench.run("--model", "classic", "--download-dataset")

    assert downloads == [(bench.dataset_dir, bench.lock)]
    assert bench.history_lines()[0]["decision"] == "accepted"


# --- l'historique ne se réécrit pas ---------------------------------------------------------------


def test_a_second_retraining_appends_to_the_history_without_touching_the_first_lines(
    bench, hub_fake, dataset
):
    publish_weak_classic(hub_fake, dataset)
    bench.run("--model", "classic")
    first = bench.history.read_bytes()

    bench.run("--model", "classic")

    second = bench.history.read_bytes()
    assert second.startswith(first)
    assert len(bench.history_lines()) == 2
    assert b"\r" not in second


# --- reprise d'un entraînement BERT interrompu ------------------------------------------------


class Crash(Exception):
    """Plantage simulé pendant l'entraînement de BERT."""


def final_weights(directory: Path):
    from safetensors.torch import load_file

    return load_file(directory / "model.safetensors")


def test_an_interrupted_bert_training_can_be_resumed_and_gives_the_same_model(
    bench, hub_fake, dataset, tiny_pretrained, tmp_path, monkeypatch
):
    publish_same_bert(hub_fake, dataset, tiny_pretrained)
    bench.run("--model", "bert")  # entraînement d'une traite : la référence
    straight = {name: tensor.clone() for name, tensor in final_weights(bench.candidate("bert")).items()}
    shutil.rmtree(bench.work_dir)
    shutil.rmtree(bench.checkpoints)
    bench.history.unlink()

    real_f1 = metrics.f1_micro
    validations = []

    def crashing_f1(true_tags, suggested, k=3):
        # La validation de BERT est la seule évaluation sur autant de posts que `dataset.val`.
        if len(true_tags) == len(dataset.val):
            validations.append(1)
            if len(validations) == 2:  # epoch 2 : le dernier checkpoint écrit est celui de l'epoch 1
                raise Crash("plantage pendant l'epoch 2")
        return real_f1(true_tags, suggested, k)

    with monkeypatch.context() as patch, pytest.raises(Crash):
        patch.setattr(metrics, "f1_micro", crashing_f1)
        bench.run("--model", "bert")
    assert not bench.history.exists()  # un réentraînement interrompu n'écrit rien dans l'historique
    assert (bench.checkpoints / "last.pt").exists()

    bench.run("--model", "bert", "--resume")

    resumed = final_weights(bench.candidate("bert"))
    assert resumed.keys() == straight.keys()
    assert all(torch.equal(resumed[name], straight[name]) for name in straight)
    assert [line["decision"] for line in bench.history_lines()] == ["refused"]


def test_without_resume_the_checkpoints_of_a_previous_training_are_ignored(
    bench, hub_fake, dataset, tiny_pretrained, capsys
):
    publish_same_bert(hub_fake, dataset, tiny_pretrained)
    bench.run("--model", "bert")
    capsys.readouterr()

    bench.run("--model", "bert")

    assert "reprise après l'epoch" not in capsys.readouterr().out
