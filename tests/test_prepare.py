"""Préparation du dataset de réentraînement, sur de petits fichiers inventés qui reproduisent
seulement le format des sources (CSV long du lab 1, CSV large du fichier de l'enseignant).

Aucun fichier du repo, aucun artefact : tout est écrit dans `tmp_path`.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from source_files import write_lab1, write_teacher

from tag_suggest import prepare


def test_teacher_file_is_read_into_the_common_format(tmp_path):
    path = write_teacher(
        tmp_path / "teacher.csv",
        ["How to sort a list in Python?;python;list;;;", "Using null in C#;c#;null;;;"],
    )

    posts = prepare.read_teacher_csv(path)

    assert list(posts.columns) == ["post_id", "date", "title", "tags", "source"]
    assert posts["title"].tolist() == ["How to sort a list in Python?", "Using null in C#"]
    assert posts["tags"].tolist() == [["python", "list"], ["c#", "null"]]  # `null` reste un tag
    assert posts["source"].tolist() == ["teacher", "teacher"]
    assert posts["date"].isna().all()  # le fichier ne donne pas de date


def test_ids_of_posts_without_identifier_are_stable_and_never_a_stack_overflow_id(tmp_path):
    rows = ["First title;python;;;;", "Second title;java;;;;", "Third title;c#;;;;"]
    forward = prepare.read_teacher_csv(write_teacher(tmp_path / "a.csv", rows))
    backward = prepare.read_teacher_csv(write_teacher(tmp_path / "b.csv", rows[::-1]))

    ids = dict(zip(forward["title"], forward["post_id"]))
    assert len(set(ids.values())) == 3
    assert ids == dict(zip(backward["title"], backward["post_id"]))  # indépendant de l'ordre
    assert all(isinstance(i, int) and i < 0 for i in ids.values())  # un post_id SO est positif


def test_id_ignores_case_and_spacing_of_the_title():
    assert prepare.stable_id("How to  sort?") == prepare.stable_id("  how to sort? ")
    assert prepare.stable_id("How to sort?") != prepare.stable_id("How to sort")


def test_teacher_file_with_an_unexpected_header_is_refused(tmp_path):
    path = tmp_path / "teacher.csv"
    path.write_text("titre;tag1\nA title;python\n", encoding="utf-8-sig")

    with pytest.raises(prepare.PrepareError, match="question"):
        prepare.read_teacher_csv(path)


def test_lab1_csv_is_read_into_the_common_format(tmp_path):
    path = write_lab1(
        tmp_path / "posts.csv",
        ["20,java,1,0,Second post", "10,python,2,0,First post", "10,list,3,1,First post"],
    )

    posts = prepare.read_lab1_csv(path)

    assert list(posts.columns) == ["post_id", "date", "title", "tags", "source"]
    assert posts["post_id"].tolist() == [10, 20]
    assert posts["tags"].tolist() == [["python", "list"], ["java"]]
    assert posts["source"].tolist() == ["lab1", "lab1"]
    assert posts["date"].isna().all()


# --- prepare_dataset : format commun -> train / validation / test historique ---

VOCABULARY = ["python", "java", "c#"]


def make_posts(rows):
    """Posts au format commun, à partir de `(post_id, title, tags[, source])`."""
    rows = [(*row, "lab1")[:4] for row in rows]
    return pd.DataFrame(
        {
            "post_id": [row[0] for row in rows],
            "date": None,
            "title": [row[1] for row in rows],
            "tags": [row[2] for row in rows],
            "source": [row[3] for row in rows],
        },
        columns=prepare.COLUMNS,
    )


def numbered_rows(count, first_id=1, tags=("python",)):
    return [(first_id + i, f"title number {first_id + i}", list(tags)) for i in range(count)]


def numbered_posts(count, first_id=1, tags=("python",)):
    return make_posts(numbered_rows(count, first_id, tags))


def ids(part):
    return sorted(int(i) for i in part["post_id"])


def test_historical_test_is_exactly_the_given_posts_and_absent_from_the_rest():
    posts = numbered_posts(100)

    dataset = prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=[3, 7, 50])

    assert ids(dataset.test) == [3, 7, 50]
    assert set(ids(dataset.train)).isdisjoint(ids(dataset.test))
    assert set(ids(dataset.val)).isdisjoint(ids(dataset.test))
    assert set(ids(dataset.train)).isdisjoint(ids(dataset.val))
    assert sorted(ids(dataset.train) + ids(dataset.val)) == sorted(set(range(1, 101)) - {3, 7, 50})


def test_the_rest_is_split_into_train_and_validation_9_to_1():
    posts = numbered_posts(100)

    dataset = prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=range(1, 11))

    assert (len(dataset.train), len(dataset.val), len(dataset.test)) == (81, 9, 10)


def test_tags_outside_the_vocabulary_are_removed_and_posts_left_without_tag_are_excluded():
    posts = make_posts(
        [
            (1, "has a known tag", ["python", "rust"]),
            (2, "only an unknown tag", ["rust"]),
            *[(10 + i, f"filler {i}", ["java"]) for i in range(10)],
        ]
    )

    dataset = prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=[])

    everything = pd.concat([dataset.train, dataset.val])
    assert 2 not in everything["post_id"].tolist()
    assert everything.set_index("post_id").loc[1, "tags"] == ["python"]
    assert dataset.vocabulary == VOCABULARY
    assert dataset.coverage == pytest.approx(11 / 12)
    assert dataset.report["without_vocabulary_tag"] == 1


def test_a_missing_historical_test_post_is_an_error():
    posts = numbered_posts(20)

    with pytest.raises(prepare.PrepareError, match="1 post"):
        prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=[1, 2, 999])


def test_a_historical_test_post_without_tag_of_the_vocabulary_is_an_error():
    posts = make_posts([(1, "one", ["python"]), (2, "two", ["rust"])])

    with pytest.raises(prepare.PrepareError, match="1 post"):
        prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=[1, 2])


def test_duplicate_identifiers_are_removed_keeping_the_first_post():
    posts = make_posts(
        [
            (1, "first copy", ["python"], "lab1"),
            (1, "other title", ["java"], "api"),
            *numbered_rows(9, first_id=10),
        ]
    )

    dataset = prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=[])

    everything = pd.concat([dataset.train, dataset.val]).set_index("post_id")
    assert everything.index.is_unique
    assert everything.loc[1, "title"] == "first copy"
    assert dataset.report["duplicates"] == 1


def test_duplicate_titles_are_removed_across_sources_ignoring_case_and_spacing():
    posts = make_posts(
        [
            (1, "How to sort a list", ["python"], "lab1"),
            (-5, "  how TO  sort a list ", ["python"], "teacher"),
            *[(10 + i, f"filler {i}", ["java"]) for i in range(8)],
        ]
    )

    dataset = prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=[])

    everything = pd.concat([dataset.train, dataset.val])
    assert 1 in everything["post_id"].tolist()
    assert -5 not in everything["post_id"].tolist()
    assert len(everything) == 9


def test_a_copy_of_a_historical_test_post_is_removed_from_train_and_validation():
    posts = make_posts(
        [
            (1, "A title that is in the historical test", ["python"], "lab1"),
            (-7, "a title that is in the historical TEST", ["python"], "teacher"),
            *[(10 + i, f"filler {i}", ["java"]) for i in range(10)],
        ]
    )

    dataset = prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=[1])

    assert ids(dataset.test) == [1]
    assert -7 not in [*dataset.train["post_id"], *dataset.val["post_id"]]


def test_two_historical_test_posts_with_the_same_title_are_both_kept():
    posts = make_posts(
        [(1, "same title", ["python"]), (2, "same title", ["java"]), *numbered_rows(10, first_id=10)]
    )

    dataset = prepare.prepare_dataset(posts, VOCABULARY, historical_test_ids=[1, 2])

    assert ids(dataset.test) == [1, 2]


def test_split_is_reproducible_for_a_given_seed_whatever_the_order_of_the_rows():
    posts = numbered_posts(200)
    shuffled = posts.sample(frac=1, random_state=3)

    first = prepare.prepare_dataset(posts, VOCABULARY, [1, 2, 3], seed=7)
    again = prepare.prepare_dataset(shuffled, VOCABULARY, [1, 2, 3], seed=7)
    other = prepare.prepare_dataset(posts, VOCABULARY, [1, 2, 3], seed=8)

    assert first.val["post_id"].tolist() == again.val["post_id"].tolist()
    assert first.train["post_id"].tolist() == again.train["post_id"].tolist()
    assert first.val["post_id"].tolist() != other.val["post_id"].tolist()


# --- écriture, relecture et révision du dataset ---


def small_dataset(seed=1):
    posts = make_posts(
        [
            (1, "Plain title", ["python"]),
            (2, "NA", ["null", "java"]),
            (3, 'Accents é, quotes " and ; semicolons\u2028and a line separator', ["c#"]),
            (-4, "from the teacher", ["python", "c#"], "teacher"),
            *numbered_rows(20, first_id=10, tags=("java",)),
        ]
    )
    return prepare.prepare_dataset(posts, ["python", "java", "c#", "null"], [1, 2], seed=seed)


def test_written_dataset_is_read_back_unchanged(tmp_path):
    dataset = small_dataset()

    prepare.write_dataset(dataset, tmp_path / "data")
    again = prepare.read_dataset(tmp_path / "data")

    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(getattr(again, name), getattr(dataset, name))
    assert again.vocabulary == dataset.vocabulary
    assert (again.seed, again.coverage, again.revision) == (dataset.seed, dataset.coverage, dataset.revision)
    assert again.report == dataset.report


def test_writing_the_same_dataset_twice_gives_identical_files(tmp_path):
    prepare.write_dataset(small_dataset(), tmp_path / "a")
    prepare.write_dataset(small_dataset(), tmp_path / "b")

    names = sorted(path.name for path in (tmp_path / "a").iterdir())
    assert {"train.jsonl", "validation.jsonl", "test_historical.jsonl", "dataset.json"} <= set(names)
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_revision_identifies_the_content_of_the_dataset():
    assert small_dataset().revision == small_dataset().revision
    assert small_dataset(seed=1).revision != small_dataset(seed=2).revision  # autre découpage
    assert small_dataset().revision.startswith("sha256:")


def test_revision_changes_when_a_title_changes():
    base = small_dataset()
    posts = pd.concat([base.train, base.val, base.test]).sort_values("post_id").reset_index(drop=True)
    posts.loc[posts["post_id"] == 1, "title"] = "Another title"

    edited = prepare.prepare_dataset(posts, base.vocabulary, [1, 2], seed=base.seed)

    assert edited.revision != base.revision


@pytest.mark.parametrize("filename", ["train.jsonl", "validation.jsonl", "test_historical.jsonl"])
def test_a_dataset_edited_after_writing_is_refused(tmp_path, filename):
    prepare.write_dataset(small_dataset(), tmp_path)
    path = tmp_path / filename
    original = path.read_bytes()
    # Octets et non texte : le mode texte change les fins de ligne sous Windows seulement. On vérifie
    # aussi que l'édition a bien eu lieu, pour ne pas « réussir » sur un fichier resté identique.
    path.write_bytes(original.replace(b'"title": "', b'"title": "Edited ', 1))
    assert path.read_bytes() != original

    with pytest.raises(prepare.PrepareError, match="révision"):
        prepare.read_dataset(tmp_path)


def test_a_dataset_with_a_post_removed_after_writing_is_refused(tmp_path):
    prepare.write_dataset(small_dataset(), tmp_path)
    path = tmp_path / "train.jsonl"
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join(lines[1:]))
    assert len(lines) > 2

    with pytest.raises(prepare.PrepareError, match="révision"):
        prepare.read_dataset(tmp_path)


def test_a_dataset_with_another_vocabulary_than_the_one_it_was_written_with_is_refused(tmp_path):
    prepare.write_dataset(small_dataset(), tmp_path)
    path = tmp_path / "dataset.json"
    manifest = json.loads(path.read_bytes())
    manifest["vocabulary"] = manifest["vocabulary"][::-1]  # mêmes tags, autre ordre
    assert manifest["vocabulary"] != small_dataset().vocabulary
    path.write_bytes(json.dumps(manifest).encode("utf-8"))

    with pytest.raises(prepare.PrepareError, match="révision"):
        prepare.read_dataset(tmp_path)


def test_reading_a_folder_that_is_not_a_dataset_is_refused(tmp_path):
    with pytest.raises(prepare.PrepareError, match="dataset.json"):
        prepare.read_dataset(tmp_path)
