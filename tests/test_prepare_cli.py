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

HISTORICAL = [1002, 1005, 1007]


@pytest.fixture
def sources(tmp_path):
    """Un CSV du lab 1 (20 posts), un fichier de l'enseignant (6 posts) et un artefact de référence.

    L'artefact de référence ne connaît que `c#` : le vocabulaire du dataset n'en dépend pas (ADR-0017).
    """
    tags = ["python"] * 12 + ["java"] * 5 + ["c#"] * 3  # python 12, java 5, c# 3
    rows = [f"{1001 + i},{tag},1,0,Lab one title {1001 + i}" for i, tag in enumerate(tags)]
    lab1 = write_lab1(tmp_path / "posts.csv", rows)
    teacher = write_teacher(
        tmp_path / "teacher.csv",
        [f"Teacher title {i};python;;;;" for i in range(5)] + ["Lab one title 1003;java;;;;"],  # un doublon
    )
    reference = tmp_path / "reference"
    write_manifest(reference, "classic", ["c#"], [])
    (reference / "test_post_ids.json").write_text(json.dumps(HISTORICAL), encoding="utf-8")
    return {
        "lab1": lab1,
        "teacher": teacher,
        "reference": reference,
        "output": tmp_path / "dataset",
        # Ni cache de collecte ni test récent par défaut : le test ne doit jamais lire `data/` du repo.
        "cache": tmp_path / "stackexchange",
        "recent": tmp_path / "recent_test.jsonl",
    }


def run(sources, *extra, teacher=True, min_tag_examples=1):
    """Lance la commande ; `teacher=False` ne passe pas `--teacher-csv` (le chemin par défaut s'applique).

    Le seuil d'exemples par tag est d'un : les jeux d'essai sont trop petits pour celui par défaut.
    """
    prepare_cli.main(
        [
            "--lab1-csv", str(sources["lab1"]),
            *(["--teacher-csv", str(sources["teacher"])] if teacher else []),
            "--reference", str(sources["reference"]),
            "--output", str(sources["output"]),
            "--api-cache", str(sources["cache"]),
            "--recent-test", str(sources["recent"]),
            "--min-tag-examples", str(min_tag_examples),
            *extra,
        ]
    )  # fmt: skip
    return prepare.read_dataset(sources["output"])


def test_prepares_the_dataset_from_both_sources_and_the_reference_artifact(sources, capsys):
    dataset = run(sources)

    assert dataset.vocabulary == ["python", "java", "c#"]  # des données, du plus au moins fréquent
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


def test_the_reference_artifact_only_gives_the_historical_test(sources):
    (sources["reference"] / "manifest.json").unlink()

    dataset = run(sources)

    assert dataset.vocabulary == ["python", "java", "c#"]


def test_the_vocabulary_threshold_and_the_excluded_tags_are_options(sources, capsys):
    dataset = run(sources, "--exclude-tags", "c#", min_tag_examples=4)

    assert dataset.vocabulary == ["python", "java"]
    assert (dataset.min_tag_examples, dataset.excluded_tags) == (4, ["c#"])
    out = capsys.readouterr().out
    assert "2 tags au vocabulaire (au moins 4 posts" in out and "tags exclus : c#" in out


def test_the_default_vocabulary_threshold_is_10_examples(sources, capsys):
    prepare_cli.main(
        [
            "--lab1-csv", str(sources["lab1"]),
            "--teacher-csv", str(sources["teacher"]),
            "--reference", str(sources["reference"]),
            "--api-cache", str(sources["cache"]),
            "--recent-test", str(sources["recent"]),
            "--output", str(sources["output"]),
        ]
    )  # fmt: skip

    dataset = prepare.read_dataset(sources["output"])
    # « java » (5 posts) et « c# » (3) restent sous le seuil.
    assert (dataset.min_tag_examples, dataset.vocabulary) == (10, ["python"])
    assert "au moins 10 posts" in capsys.readouterr().out


def test_without_the_historical_test_ids_the_command_says_how_to_get_them(sources):
    (sources["reference"] / "test_post_ids.json").unlink()

    with pytest.raises(SystemExit, match="tag-suggest-download"):
        run(sources)


def test_a_missing_teacher_file_is_reported(sources):
    sources["teacher"].unlink()

    with pytest.raises(SystemExit, match="teacher.csv"):
        run(sources)


def test_without_the_teacher_file_at_the_default_path_the_preparation_goes_on_and_says_so(
    sources, monkeypatch, capsys
):
    monkeypatch.setattr(prepare_cli, "TEACHER_CSV", sources["teacher"].with_name("not-there.csv"))

    dataset = run(sources, teacher=False)

    assert set(pd.concat([dataset.train, dataset.val])["source"]) == {"lab1"}  # le lab 1 seul
    assert sorted(dataset.test["post_id"]) == HISTORICAL
    out = capsys.readouterr().out
    assert "fichier de l'enseignant" in out and "facultatif" in out and "not-there.csv" in out


def test_the_teacher_file_at_the_default_path_is_used_when_it_is_there(sources, monkeypatch, capsys):
    monkeypatch.setattr(prepare_cli, "TEACHER_CSV", sources["teacher"])

    dataset = run(sources, teacher=False)

    assert "teacher" in set(pd.concat([dataset.train, dataset.val])["source"])
    assert "facultatif" not in capsys.readouterr().out


def test_without_the_teacher_file_the_api_posts_still_make_the_dataset(sources, monkeypatch):
    monkeypatch.setattr(prepare_cli, "TEACHER_CSV", sources["teacher"].with_name("not-there.csv"))
    write_api_sources(sources, [api_post(9100, "An api title for training", ["java"]), *RECENT], RECENT)

    dataset = run(sources, teacher=False)

    assert set(pd.concat([dataset.train, dataset.val])["source"]) == {"lab1", "api"}
    assert sorted(dataset.recent["post_id"]) == [9001, 9002]


def test_a_historical_test_post_missing_from_the_sources_stops_the_preparation(sources):
    (sources["reference"] / "test_post_ids.json").write_text(json.dumps([*HISTORICAL, 5]), encoding="utf-8")

    with pytest.raises(SystemExit, match="test historique"):
        run(sources)
    assert not sources["output"].exists()  # rien d'écrit à moitié


def api_post(post_id, title, tags, date="2024-05-06T07:08:09Z"):
    return {"post_id": post_id, "date": date, "title": title, "tags": tags}


def write_api_sources(sources, cached, recent):
    """Un cache de collecte (`pages.jsonl`) et un test récent figé (`recent_test.jsonl`)."""
    sources["cache"].mkdir()
    lines = [json.dumps({"request": f"y2020:{i}", "posts": [post]}) + "\n" for i, post in enumerate(cached)]
    (sources["cache"] / "pages.jsonl").write_bytes("".join(lines).encode("utf-8"))
    lines = [json.dumps(post) + "\n" for post in recent]
    sources["recent"].write_bytes("".join(lines).encode("utf-8"))


RECENT = [
    api_post(9001, "A recent question one", ["python"]),
    api_post(9002, "A recent question two", ["c#"]),
]


def test_the_api_posts_join_the_training_and_the_recent_test_is_a_part_of_its_own(sources, capsys):
    cached = [
        *RECENT,  # les posts du test récent sont aussi dans le cache : ils n'y sont qu'une fois
        api_post(9100, "An api title for training", ["java"]),
        api_post(9101, "Teacher title 2", ["python"]),  # même titre qu'un post de l'enseignant
        api_post(9102, "Only a tag too rare for the vocabulary", ["rust"]),
    ]
    write_api_sources(sources, cached, RECENT)

    dataset = run(sources, min_tag_examples=2)

    assert sorted(dataset.recent["post_id"]) == [9001, 9002]
    assert set(dataset.recent["source"]) == {"api"}
    assert dataset.recent["date"].tolist() == ["2024-05-06T07:08:09Z"] * 2
    rest = pd.concat([dataset.train, dataset.val])
    assert not set(rest["post_id"]) & {9001, 9002}  # absents de l'entraînement et de la validation
    assert 9100 in set(rest["post_id"]) and 9102 not in set(rest["post_id"])
    api_rest = rest[rest["source"] == "api"]
    # 9101 reprend un titre de l'enseignant : c'est le post de l'enseignant qui reste.
    assert sorted(api_rest["post_id"]) == [9100]
    assert sorted(dataset.test["post_id"]) == HISTORICAL  # le test historique ne bouge pas
    out = capsys.readouterr().out
    assert "test récent : 2 posts" in out


def test_a_teacher_copy_of_a_recent_test_post_is_removed_from_the_training(sources):
    # Le fichier de l'enseignant contient « Teacher title 0 » : le même titre, normalisé, est au test récent.
    recent = [api_post(9001, "  teacher TITLE 0 ", ["python"])]
    write_api_sources(sources, recent, recent)

    dataset = run(sources)

    assert dataset.recent["post_id"].tolist() == [9001]
    rest = pd.concat([dataset.train, dataset.val])
    assert "Teacher title 0" not in rest["title"].tolist()
    assert len(rest) == 17 + 4  # les 5 posts de l'enseignant moins la copie, sans le doublon avec le lab 1


def test_without_collection_the_dataset_has_no_recent_test_and_says_how_to_get_one(sources, capsys):
    dataset = run(sources)

    assert dataset.recent.empty
    assert "tag-suggest-collect" in capsys.readouterr().out


def test_recent_test_posts_without_tag_of_the_vocabulary_are_dropped_and_counted(sources, capsys):
    recent = [api_post(9001, "Out of vocabulary", ["rust"]), api_post(9002, "A python one", ["python"])]
    write_api_sources(sources, [], recent)

    dataset = run(sources, min_tag_examples=2)

    assert dataset.recent["post_id"].tolist() == [9002]
    assert "test récent : 1 posts" in (out := capsys.readouterr().out)
    assert "1 sans tag du vocabulaire" in out


def test_a_recent_test_whose_posts_are_all_dropped_is_said(sources, capsys):
    write_api_sources(sources, [], [api_post(9001, "Out of vocabulary", ["rust"])])

    dataset = run(sources, min_tag_examples=2)

    assert dataset.recent.empty
    assert "aucun des 1 posts" in capsys.readouterr().out


def test_a_damaged_recent_test_stops_the_preparation(sources):
    sources["recent"].write_bytes(b'{"post_id": 9001, "da')

    with pytest.raises(SystemExit, match="recent_test.jsonl"):
        run(sources)


def test_preparing_again_after_a_new_collection_does_not_change_the_recent_test(sources):
    write_api_sources(sources, [*RECENT, api_post(9100, "First api title", ["java"])], RECENT)
    frozen = sources["recent"].read_bytes()
    first = run(sources)

    # Une nouvelle collecte apporte d'autres posts, récents compris.
    june = "2024-06-01T00:00:00Z"
    more = [api_post(9200 + i, f"A newer api title {i}", ["python"], june) for i in range(5)]
    lines = "".join(json.dumps({"request": f"r:{i}", "posts": [post]}) + "\n" for i, post in enumerate(more))
    with (sources["cache"] / "pages.jsonl").open("ab") as file:
        file.write(lines.encode("utf-8"))
    second = run(sources)

    assert sources["recent"].read_bytes() == frozen
    pd.testing.assert_frame_equal(second.recent, first.recent)
    assert sorted(second.recent["post_id"]) == [9001, 9002]
    # Les nouveaux posts, même récents, servent à l'entraînement.
    assert {9200, 9204} <= set(pd.concat([second.train, second.val])["post_id"])


def write_incremental_cache(sources, new_count, anchor="2024-05-06T07:08:09+00:00"):
    """Le cache d'une collecte incrémentale : l'état (instant de départ) et des pages `i:` plus récentes."""
    write_api_sources(sources, [*RECENT, api_post(9100, "An api title for training", ["java"])], RECENT)
    (sources["cache"] / "state.json").write_text(
        json.dumps({"anchor": anchor, "backoff_until": None}) + "\n", encoding="utf-8"
    )
    newer = "2024-06-01T00:00:00Z"
    posts = [api_post(9200 + i, f"A newer api title {i}", ["python"], newer) for i in range(new_count)]
    lines = "".join(json.dumps({"request": f"i:{i}", "posts": [post]}) + "\n" for i, post in enumerate(posts))
    with (sources["cache"] / "pages.jsonl").open("ab") as file:
        file.write(lines.encode("utf-8"))


def test_the_new_posts_of_the_incremental_collection_are_read_without_any_option(sources):
    write_incremental_cache(sources, 5)

    dataset = run(sources, "--reserve-fraction", "0")

    assert {9200, 9204} <= set(pd.concat([dataset.train, dataset.val])["post_id"])
    assert dataset.reserved["count"] == 0


def test_a_fifth_of_the_new_posts_is_reserved_by_default_and_the_command_says_so(sources, capsys):
    write_incremental_cache(sources, 200)

    dataset = run(sources)

    assert dataset.reserved["fraction"] == 0.2 and dataset.reserved["after"] == "2024-05-06T07:08:09Z"
    reserved = set(dataset.reserved["post_ids"])
    assert 20 <= len(reserved) <= 60 and reserved <= set(range(9200, 9400))
    everything = pd.concat([dataset.train, dataset.val, dataset.test, dataset.recent])
    assert not reserved & set(everything["post_id"])
    assert f"{len(reserved)} posts réservés" in capsys.readouterr().out


def test_the_reserved_fraction_is_an_option(sources):
    write_incremental_cache(sources, 20)

    everything = run(sources, "--reserve-fraction", "1")

    assert sorted(everything.reserved["post_ids"]) == list(range(9200, 9220))
    assert sorted(everything.recent["post_id"]) == [9001, 9002]  # le test récent figé ne change pas


def test_without_a_collection_state_nothing_is_reserved(sources, capsys):
    write_api_sources(sources, [*RECENT, api_post(9100, "An api title for training", ["java"])], RECENT)

    dataset = run(sources)

    assert dataset.reserved is None
    assert "réservés" not in capsys.readouterr().out


def test_an_unreadable_collection_state_stops_the_preparation(sources):
    write_incremental_cache(sources, 3)
    (sources["cache"] / "state.json").write_text("{", encoding="utf-8")

    with pytest.raises(SystemExit, match="state.json"):
        run(sources)


def test_preparing_does_not_import_the_models():
    code = (
        "import sys\n"
        "import tag_suggest.cli.prepare\n"
        "loaded = [m for m in ('torch', 'sklearn', 'transformers') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
