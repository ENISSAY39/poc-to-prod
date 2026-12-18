"""`tag-suggest-train` : sur un dataset préparé (ADR-0016) et, sans régression, sur le CSV du lab 1.

Modèle classique réel sur de petites données de `tmp_path` ; ni réseau ni GPU.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from source_files import write_lab1

from tag_suggest import prepare
from tag_suggest.cli import train as train_cli
from tag_suggest.models import load_artifact
from tag_suggest.models.artifact import read_manifest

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
