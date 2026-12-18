"""`tag-suggest-prepare` : de bout en bout sur de petits fichiers de `tmp_path`, sans artefact du repo."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest
from source_files import write_lab1, write_teacher

from tag_suggest import prepare
from tag_suggest.cli import prepare as prepare_cli
from tag_suggest.models.artifact import write_manifest

MANIFEST_VOCABULARY = ["java", "python", "c#"]  # ordre volontairement différent du comptage des tags
HISTORICAL = [1002, 1005, 1007]


@pytest.fixture
def sources(tmp_path):
    """Un CSV du lab 1 (20 posts), un fichier de l'enseignant (6 posts) et un artefact de référence."""
    tags = ["python"] * 12 + ["java"] * 5 + ["c#"] * 3  # python 12, java 5, c# 3
    rows = [f"{1001 + i},{tag},1,0,Lab one title {1001 + i}" for i, tag in enumerate(tags)]
    lab1 = write_lab1(tmp_path / "posts.csv", rows)
    teacher = write_teacher(
        tmp_path / "teacher.csv",
        [f"Teacher title {i};python;;;;" for i in range(5)] + ["Lab one title 1003;java;;;;"],  # un doublon
    )
    reference = tmp_path / "reference"
    write_manifest(reference, "classic", MANIFEST_VOCABULARY, [])
    (reference / "test_post_ids.json").write_text(json.dumps(HISTORICAL), encoding="utf-8")
    return {"lab1": lab1, "teacher": teacher, "reference": reference, "output": tmp_path / "dataset"}


def run(sources, *extra):
    prepare_cli.main(
        [
            "--lab1-csv", str(sources["lab1"]),
            "--teacher-csv", str(sources["teacher"]),
            "--reference", str(sources["reference"]),
            "--output", str(sources["output"]),
            *extra,
        ]
    )  # fmt: skip
    return prepare.read_dataset(sources["output"])


def test_prepares_the_dataset_from_both_sources_and_the_reference_artifact(sources, capsys):
    dataset = run(sources)

    assert dataset.vocabulary == MANIFEST_VOCABULARY  # celui du modèle publié, pas un recomptage
    assert sorted(dataset.test["post_id"]) == HISTORICAL
    rest = pd.concat([dataset.train, dataset.val])
    assert set(rest["source"]) == {"lab1", "teacher"}
    assert (rest[rest["source"] == "teacher"]["post_id"] < 0).all()
    assert len(rest) == 17 + 5  # 20 posts - 3 de test + 5 de l'enseignant (le doublon est retiré)
    assert dataset.report["duplicates"] == 1
    assert dataset.revision in capsys.readouterr().out


def test_the_seed_is_an_option(sources):
    first = run(sources, "--seed", "1")
    other = run(sources, "--seed", "2")

    assert first.seed == 1
    assert first.revision != other.revision


def test_without_manifest_the_vocabulary_is_recomputed_from_the_lab1_csv(sources):
    (sources["reference"] / "manifest.json").unlink()

    dataset = run(sources)

    assert dataset.vocabulary == ["python", "java", "c#"]  # du plus au moins fréquent


def test_without_the_historical_test_ids_the_command_says_how_to_get_them(sources):
    (sources["reference"] / "test_post_ids.json").unlink()

    with pytest.raises(SystemExit, match="tag-suggest-download"):
        run(sources)


def test_a_missing_teacher_file_is_reported(sources):
    sources["teacher"].unlink()

    with pytest.raises(SystemExit, match="teacher.csv"):
        run(sources)


def test_a_historical_test_post_missing_from_the_sources_stops_the_preparation(sources):
    (sources["reference"] / "test_post_ids.json").write_text(json.dumps([*HISTORICAL, 5]), encoding="utf-8")

    with pytest.raises(SystemExit, match="test historique"):
        run(sources)
    assert not sources["output"].exists()  # rien d'écrit à moitié


def test_preparing_does_not_import_the_models():
    code = (
        "import sys\n"
        "import tag_suggest.cli.prepare\n"
        "loaded = [m for m in ('torch', 'sklearn', 'transformers') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
