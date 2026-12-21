"""`tag-suggest-train` : sur un dataset préparé (ADR-0016) et, sans régression, sur le CSV du lab 1.

Modèle classique réel et BERT minuscules (tests/tiny_bert.py), sur de petites données de `tmp_path` ;
ni réseau ni GPU.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest
from source_files import write_lab1
from tiny_bert import save_tiny_bert, save_tiny_distilbert

from tag_suggest import prepare, training
from tag_suggest.cli import train as train_cli
from tag_suggest.models import bert as bert_module
from tag_suggest.models import load_artifact
from tag_suggest.models.artifact import read_manifest
from tag_suggest.models.onnx_bert import OnnxBertSuggester

VOCABULARY = ["python", "java", "c#"]
TITLES = {
    "python": "how to sort a python list number {i}",
    "java": "java stream filter example number {i}",
    "c#": "c# linq group by query number {i}",
}
HISTORICAL = [1, 2, 3, 31, 32, 33, 61, 62, 63]  # trois posts par tag


def lab1_rows():
    """90 posts, 30 par tag, identifiants 1 à 90 (les 30 premiers python, puis java, puis c#)."""
    return [
        f"{i + 1 + 30 * n},{tag},1,0,{TITLES[tag].format(i=i + 30 * n)}"
        for n, tag in enumerate(VOCABULARY)
        for i in range(30)
    ]


@pytest.fixture
def prepared(tmp_path):
    posts = pd.DataFrame(
        {
            "post_id": range(1, 91),
            "date": None,
            "title": [TITLES[VOCABULARY[i // 30]].format(i=i) for i in range(90)],
            "tags": [[VOCABULARY[i // 30]] for i in range(90)],
            "source": "lab1",
        }
    )
    dataset = prepare.prepare_dataset(posts, HISTORICAL, seed=5, min_tag_examples=5)
    return prepare.write_dataset(dataset, tmp_path / "dataset"), dataset


def test_trains_on_the_prepared_dataset_and_evaluates_on_the_historical_test(tmp_path, prepared):
    directory, dataset = prepared
    output = tmp_path / "out"

    train_cli.main(["--model", "classic", "--dataset", str(directory), "--output", str(output)])

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["n_train"], metrics["n_val"], metrics["n_test"]) == (
        len(dataset.train),
        len(dataset.val),
        len(HISTORICAL),
    )
    assert metrics["seed"] == 5  # la graine du découpage, notée par la préparation
    assert metrics["data_revision"] == dataset.revision
    assert 0 <= metrics["f1_micro"] <= 1
    assert json.loads((output / "test_post_ids.json").read_text(encoding="utf-8")) == HISTORICAL
    manifest = read_manifest(output)
    assert manifest.data_revision == dataset.revision
    assert sorted(dataset.vocabulary) == sorted(VOCABULARY)
    assert manifest.vocabulary == dataset.vocabulary
    assert load_artifact(output).vocabulary == dataset.vocabulary
    # Vocabulaire tiré des données : le réglage du réentraînement (coefficients creux, ADR-0017).
    assert (metrics["min_tag_examples"], metrics["max_weights_per_tag"]) == (5, 5000)


def test_the_model_trained_on_the_dataset_learns_from_it(tmp_path, prepared):
    directory, _ = prepared
    output = tmp_path / "out"

    train_cli.main(["--model", "classic", "--dataset", str(directory), "--output", str(output)])

    suggestion = load_artifact(output).suggest(["java stream filter"], k=1)[0]
    assert suggestion[0][0] == "java"


def test_a_dataset_edited_after_preparation_is_refused(tmp_path, prepared):
    directory, _ = prepared
    (directory / "test_historical.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(SystemExit, match="révision"):
        train_cli.main(["--model", "classic", "--dataset", str(directory), "--output", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("option", [["--data", "x.csv"], ["--seed", "1"], ["--vocabulary-size", "10"]])
def test_dataset_cannot_be_combined_with_the_options_of_the_csv(tmp_path, prepared, option):
    directory, _ = prepared

    with pytest.raises(SystemExit) as exit_info:
        train_cli.main(["--model", "classic", "--dataset", str(directory), *option])

    assert exit_info.value.code == 2


def test_the_csv_of_the_lab_is_still_the_default_source(tmp_path):
    csv = write_lab1(tmp_path / "posts.csv", lab1_rows())
    output = tmp_path / "out"

    train_cli.main(["--model", "classic", "--data", str(csv), "--output", str(output)])

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert {"precision@3", "recall@3", "f1_micro", "f1_macro", "n_train", "n_val", "n_test", "seed"} <= set(
        metrics
    )
    assert metrics["seed"] == 42
    assert "data_revision" not in metrics
    assert "max_weights_per_tag" not in metrics  # le flux du lab 1 ne change pas
    assert read_manifest(output).data_revision is None
    assert load_artifact(output).vocabulary


# --- BERT : artefact ONNX sur un dataset préparé, torch sur le CSV du lab 1 ------------------------

ONNX_ARTIFACT = {
    "manifest.json",
    "metrics.json",
    "model.onnx",
    "model.onnx.data",
    "test_post_ids.json",
    "tokenizer.json",
}


@pytest.fixture
def tiny_models(tmp_path, monkeypatch):
    """Remplace les deux modèles pré-entraînés par des minuscules, avec deux epochs."""
    save_tiny_distilbert(tmp_path / "pretrained" / "distilbert")
    save_tiny_bert(tmp_path / "pretrained" / "bert", ["un", "autre", "vocabulaire"])
    retraining = replace(
        bert_module.RETRAINING_HYPERPARAMETERS,
        pretrained=str(tmp_path / "pretrained" / "distilbert"),
        max_epochs=2,
    )
    lab = replace(
        bert_module.Hyperparameters(), pretrained=str(tmp_path / "pretrained" / "bert"), max_epochs=1
    )
    monkeypatch.setattr(bert_module, "RETRAINING_HYPERPARAMETERS", retraining)
    monkeypatch.setattr(bert_module, "Hyperparameters", lambda: lab)


def train_bert(tmp_path, *source, resume=False):
    options = ["--output", str(tmp_path / "out" / "bert"), "--checkpoints-dir", str(tmp_path / "checkpoints")]
    train_cli.main(["--model", "bert", *map(str, source), *options, *(["--resume"] if resume else [])])
    return tmp_path / "out" / "bert"


def files_of(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def test_bert_trained_on_a_dataset_gives_an_onnx_artifact(tmp_path, prepared, tiny_models):
    directory, dataset = prepared

    output = train_bert(tmp_path, "--dataset", directory)

    assert files_of(output).keys() == ONNX_ARTIFACT
    manifest = read_manifest(output)
    assert (manifest.type, manifest.data_revision) == ("bert-onnx", dataset.revision)
    assert load_artifact(output).vocabulary == dataset.vocabulary
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert {"precision@3", "recall@3", "f1_micro", "f1_macro", "best_epoch"} <= metrics.keys()
    assert (metrics["n_test"], metrics["min_tag_examples"]) == (len(HISTORICAL), 5)
    assert metrics["val_f1_micro_by_epoch"].keys() == {"1", "2"}
    assert json.loads((output / "test_post_ids.json").read_text(encoding="utf-8")) == HISTORICAL
    assert [path.name for path in output.parent.iterdir()] == ["bert"]  # aucun dossier de travail


def test_the_metrics_of_bert_are_those_of_the_onnx_model_that_is_served(
    tmp_path, prepared, tiny_models, monkeypatch
):
    # Le modèle relu suggère toujours `java`, un tiers du test : aucune autre source ne donne ces scores.
    monkeypatch.setattr(
        OnnxBertSuggester, "suggest", lambda self, titles, k=3: [[("java", 1.0)] for _ in titles]
    )

    output = train_bert(tmp_path, "--dataset", prepared[0])

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["recall@3"] == pytest.approx(1 / 3)
    assert metrics["f1_macro"] == pytest.approx(0.5 / 3)  # java : précision 1/3, rappel 1 ; 0 ailleurs


def test_a_new_kind_of_artifact_leaves_no_file_of_the_previous_one(tmp_path, prepared, tiny_models):
    csv = write_lab1(tmp_path / "posts.csv", lab1_rows())
    output = train_bert(tmp_path, "--data", csv)
    torch_files = files_of(output).keys()
    assert read_manifest(output).type == "bert"
    assert "model.safetensors" in torch_files
    (output / "notes.txt").write_text("à garder", encoding="utf-8")

    train_bert(tmp_path, "--dataset", prepared[0])
    assert files_of(output).keys() == ONNX_ARTIFACT | {"notes.txt"}
    assert load_artifact(output).suggest(["java stream"], k=1)

    train_bert(tmp_path, "--data", csv)
    assert files_of(output).keys() == torch_files | {"notes.txt"}
    assert load_artifact(output).suggest(["java stream"], k=1)


def test_a_folder_that_is_not_an_artifact_is_refused_before_training(
    tmp_path, prepared, tiny_models, monkeypatch
):
    output = tmp_path / "out" / "bert"
    output.mkdir(parents=True)
    (output / "config.json").write_text("{}", encoding="utf-8")  # le fichier d'un autre projet
    monkeypatch.setattr(bert_module.BertSuggester, "fit", lambda *_, **__: pytest.fail("entraîné"))

    with pytest.raises(SystemExit, match="config.json"):
        train_bert(tmp_path, "--dataset", prepared[0])

    assert files_of(output) == {"config.json": b"{}"}


def test_a_failure_after_training_keeps_the_previous_artifact(tmp_path, prepared, tiny_models, monkeypatch):
    output = train_bert(tmp_path, "--dataset", prepared[0])
    before = files_of(output)

    def broken(*args, **kwargs):
        raise RuntimeError("évaluation impossible")

    monkeypatch.setattr(training.metrics, "evaluate", broken)
    with pytest.raises(RuntimeError, match="évaluation impossible"):
        train_bert(tmp_path, "--dataset", prepared[0])

    assert files_of(output) == before
    assert [path.name for path in output.parent.iterdir()] == ["bert"]


def test_an_interrupted_training_of_bert_on_a_dataset_resumes_to_the_same_model(
    tmp_path, prepared, tiny_models, monkeypatch
):
    straight = files_of(train_bert(tmp_path / "straight", "--dataset", prepared[0]))

    real_f1, calls = bert_module.metrics.f1_micro, iter([1, 2])

    def interrupted(*args):
        if next(calls) == 2:
            raise KeyboardInterrupt
        return real_f1(*args)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(bert_module.metrics, "f1_micro", interrupted)
        train_bert(tmp_path, "--dataset", prepared[0])
    assert not (tmp_path / "out" / "bert").exists()

    resumed = files_of(train_bert(tmp_path, "--dataset", prepared[0], resume=True))

    assert resumed["model.onnx"] == straight["model.onnx"]
    assert resumed["metrics.json"] == straight["metrics.json"]


def test_bert_does_not_resume_on_a_dataset_a_training_on_the_csv(tmp_path, prepared, tiny_models):
    train_bert(tmp_path, "--data", write_lab1(tmp_path / "posts.csv", lab1_rows()))

    with pytest.raises(SystemExit, match="group_by_length"):
        train_bert(tmp_path, "--dataset", prepared[0], resume=True)
