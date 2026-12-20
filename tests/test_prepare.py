"""Préparation du dataset de réentraînement, sur de petits fichiers inventés qui reproduisent
seulement le format des sources (CSV long du lab 1, CSV large du fichier de l'enseignant).

Aucun fichier du repo, aucun artefact : tout est écrit dans `tmp_path`.
"""

from __future__ import annotations

import hashlib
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


def prepare_posts(posts, historical_test_ids, **options):
    """`prepare_dataset` avec un seuil d'un exemple : les jeux d'essai sont trop petits pour 20."""
    options.setdefault("min_tag_examples", 1)
    return prepare.prepare_dataset(posts, historical_test_ids, **options)


def ids(part):
    return sorted(int(i) for i in part["post_id"])


def test_historical_test_is_exactly_the_given_posts_and_absent_from_the_rest():
    posts = numbered_posts(100)

    dataset = prepare_posts(posts, historical_test_ids=[3, 7, 50])

    assert ids(dataset.test) == [3, 7, 50]
    assert set(ids(dataset.train)).isdisjoint(ids(dataset.test))
    assert set(ids(dataset.val)).isdisjoint(ids(dataset.test))
    assert set(ids(dataset.train)).isdisjoint(ids(dataset.val))
    assert sorted(ids(dataset.train) + ids(dataset.val)) == sorted(set(range(1, 101)) - {3, 7, 50})


def test_the_rest_is_split_into_train_and_validation_9_to_1():
    posts = numbered_posts(100)

    dataset = prepare_posts(posts, historical_test_ids=range(1, 11))

    assert (len(dataset.train), len(dataset.val), len(dataset.test)) == (81, 9, 10)


def test_the_vocabulary_is_every_tag_with_enough_training_examples_most_frequent_first():
    posts = make_posts(
        [
            *numbered_rows(30, first_id=1, tags=("python",)),
            *numbered_rows(40, first_id=100, tags=("java", "stream")),
            *numbered_rows(2, first_id=200, tags=("rare",)),
        ]
    )

    dataset = prepare.prepare_dataset(posts, [], min_tag_examples=10)

    assert dataset.vocabulary == ["java", "stream", "python"]  # ex aequo par ordre alphabétique
    assert dataset.min_tag_examples == 10


def test_the_threshold_counts_the_training_posts_only():
    posts = make_posts(
        [
            *numbered_rows(3, first_id=1, tags=("python", "tests-only")),  # test historique
            *numbered_rows(2, first_id=4, tags=("python", "tests-only")),  # test récent
            *numbered_rows(30, first_id=10, tags=("python",)),
        ]
    )

    dataset = prepare.prepare_dataset(posts, [1, 2, 3], recent_test_ids=[4, 5], min_tag_examples=3)

    assert dataset.vocabulary == ["python"]
    assert dataset.test["tags"].tolist() == [["python"]] * 3


def test_the_test_posts_keep_all_their_tags_of_the_new_vocabulary():
    posts = make_posts(
        [(1, "historical", ["python", "typescript"]), *numbered_rows(30, 10, tags=("python", "typescript"))]
    )

    dataset = prepare.prepare_dataset(posts, [1], min_tag_examples=10)

    assert dataset.test["tags"].tolist() == [["python", "typescript"]]


def test_rare_tags_are_removed_and_posts_left_without_tag_are_excluded():
    posts = make_posts(
        [
            (1, "has a known tag", ["java", "rust"]),
            (2, "only a rare tag", ["rust"]),
            *[(10 + i, f"filler {i}", ["java"]) for i in range(10)],
        ]
    )

    dataset = prepare.prepare_dataset(posts, [], min_tag_examples=3)

    everything = pd.concat([dataset.train, dataset.val])
    assert 2 not in everything["post_id"].tolist()
    assert everything.set_index("post_id").loc[1, "tags"] == ["java"]
    assert dataset.vocabulary == ["java"]
    assert dataset.coverage == pytest.approx(11 / 12)
    assert dataset.report["without_vocabulary_tag"] == 1
    assert dataset.report["distinct_tags"] <= 2


QUESTION_TYPES = ["advice", "best-practices", "tooling-recommendation"]


def test_the_tags_that_name_a_kind_of_question_are_excluded_by_default():
    posts = make_posts(
        [
            *numbered_rows(30, tags=("python", *QUESTION_TYPES)),
            (100, "only a kind of question", ["advice"]),
        ]
    )

    dataset = prepare.prepare_dataset(posts, [], min_tag_examples=5)

    assert dataset.vocabulary == ["python"]
    assert dataset.excluded_tags == QUESTION_TYPES
    assert 100 not in [*dataset.train["post_id"], *dataset.val["post_id"]]


def test_the_excluded_tags_can_be_chosen():
    posts = make_posts(numbered_rows(30, tags=("python", "advice")))

    dataset = prepare.prepare_dataset(posts, [], min_tag_examples=5, excluded_tags=["python"])

    assert dataset.vocabulary == ["advice"]
    assert dataset.excluded_tags == ["python"]


def test_a_threshold_that_no_tag_reaches_is_an_error():
    with pytest.raises(prepare.PrepareError, match="min-tag-examples"):
        prepare.prepare_dataset(numbered_posts(20), [], min_tag_examples=50)


def test_a_threshold_below_one_is_an_error():
    with pytest.raises(prepare.PrepareError, match="au moins 1"):
        prepare.prepare_dataset(numbered_posts(20), [], min_tag_examples=0)


def test_a_missing_historical_test_post_is_an_error():
    posts = numbered_posts(20)

    with pytest.raises(prepare.PrepareError, match="1 post"):
        prepare_posts(posts, historical_test_ids=[1, 2, 999])


def test_a_historical_test_post_without_tag_of_the_vocabulary_is_an_error():
    posts = make_posts([(1, "one", ["python"]), (2, "two", ["rust"]), *numbered_rows(10, first_id=10)])

    with pytest.raises(prepare.PrepareError, match="1 post.*vocabulaire"):
        prepare_posts(posts, historical_test_ids=[1, 2])


def test_duplicate_identifiers_are_removed_keeping_the_first_post():
    posts = make_posts(
        [
            (1, "first copy", ["python"], "lab1"),
            (1, "other title", ["java"], "api"),
            *numbered_rows(9, first_id=10),
        ]
    )

    dataset = prepare_posts(posts, historical_test_ids=[])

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

    dataset = prepare_posts(posts, historical_test_ids=[])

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
            *numbered_rows(5, first_id=50),  # python doit être au vocabulaire, donc à l'entraînement
        ]
    )

    dataset = prepare_posts(posts, historical_test_ids=[1])

    assert ids(dataset.test) == [1]
    assert -7 not in [*dataset.train["post_id"], *dataset.val["post_id"]]


def test_two_historical_test_posts_with_the_same_title_are_both_kept():
    posts = make_posts(
        [
            (1, "same title", ["python"]),
            (2, "same title", ["java"]),
            *numbered_rows(10, first_id=10),
            *numbered_rows(5, first_id=50, tags=("java",)),
        ]
    )

    dataset = prepare_posts(posts, historical_test_ids=[1, 2])

    assert ids(dataset.test) == [1, 2]


def test_split_is_reproducible_for_a_given_seed_whatever_the_order_of_the_rows():
    posts = numbered_posts(200)
    shuffled = posts.sample(frac=1, random_state=3)

    first = prepare_posts(posts, [1, 2, 3], seed=7)
    again = prepare_posts(shuffled, [1, 2, 3], seed=7)
    other = prepare_posts(posts, [1, 2, 3], seed=8)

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
            *numbered_rows(6, first_id=40, tags=("python", "null", "c#")),
        ]
    )
    return prepare_posts(posts, [1, 2], seed=seed)


def test_written_dataset_is_read_back_unchanged(tmp_path):
    dataset = small_dataset()

    prepare.write_dataset(dataset, tmp_path / "data")
    again = prepare.read_dataset(tmp_path / "data")

    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(getattr(again, name), getattr(dataset, name))
    assert again.vocabulary == dataset.vocabulary
    assert (again.seed, again.coverage, again.revision) == (dataset.seed, dataset.coverage, dataset.revision)
    assert again.report == dataset.report
    assert (again.min_tag_examples, again.excluded_tags) == (1, sorted(QUESTION_TYPES))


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

    edited = prepare_posts(posts, [1, 2], seed=base.seed)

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


# --- source API et test récent ---


def write_cache(directory, requests):
    """Un cache de collecte (`pages.jsonl`) à partir de `{clé de requête : [posts]}`."""
    directory.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"request": key, "posts": posts}) + "\n" for key, posts in requests.items()]
    (directory / "pages.jsonl").write_bytes("".join(lines).encode("utf-8"))
    return directory


def api_post(post_id, title, tags, date="2024-05-06T07:08:09Z"):
    return {"post_id": post_id, "date": date, "title": title, "tags": tags}


def test_posts_collected_from_the_api_are_read_into_the_common_format(tmp_path):
    cache = write_cache(
        tmp_path / "cache",
        {
            "y2014:0": [api_post(7001, "A first api title", ["python", "null"])],
            "y2015:0": [api_post(7002, "A second api title", ["java"], "2015-01-02T03:04:05Z")],
            "y2014:1": [api_post(7001, "A first api title", ["python", "null"])],  # même post, autre requête
        },
    )

    posts = prepare.read_api_posts(cache)

    assert list(posts.columns) == ["post_id", "date", "title", "tags", "source"]
    assert posts["post_id"].tolist() == [7001, 7002]
    assert posts["date"].tolist() == ["2024-05-06T07:08:09Z", "2015-01-02T03:04:05Z"]
    assert posts["tags"].tolist() == [["python", "null"], ["java"]]
    assert posts["source"].tolist() == ["api", "api"]


def test_without_a_cache_there_are_no_api_posts(tmp_path):
    posts = prepare.read_api_posts(tmp_path / "missing")

    assert list(posts.columns) == prepare.COLUMNS
    assert posts.empty


def test_the_frozen_recent_test_is_read_into_the_common_format(tmp_path):
    path = tmp_path / "recent_test.jsonl"
    path.write_bytes(
        (json.dumps(api_post(9001, "Recent one", ["python"])) + "\n").encode("utf-8")
        + (json.dumps(api_post(9002, "Recent two", ["c#"])) + "\n").encode("utf-8")
    )

    posts = prepare.read_recent_test(path)

    assert posts["post_id"].tolist() == [9001, 9002]
    assert posts["source"].tolist() == ["api", "api"]
    assert posts["date"].tolist() == ["2024-05-06T07:08:09Z"] * 2


def test_an_unreadable_recent_test_is_a_preparation_error(tmp_path):
    path = tmp_path / "recent_test.jsonl"
    path.write_bytes(b'{"post_id": 1, "da')

    with pytest.raises(prepare.PrepareError, match="recent_test.jsonl"):
        prepare.read_recent_test(path)


def test_recent_test_is_exactly_the_given_posts_and_absent_from_the_rest():
    posts = numbered_posts(100)

    dataset = prepare_posts(posts, [3, 7], recent_test_ids=[20, 40, 60])

    assert ids(dataset.recent) == [20, 40, 60]
    assert ids(dataset.test) == [3, 7]  # le test historique ne change pas
    rest = set(ids(dataset.train)) | set(ids(dataset.val))
    assert rest.isdisjoint(ids(dataset.recent))
    assert rest == set(range(1, 101)) - {3, 7, 20, 40, 60}


def test_without_recent_test_ids_the_recent_test_is_empty():
    dataset = prepare_posts(numbered_posts(30), [1])

    assert dataset.recent.empty
    assert list(dataset.recent.columns) == prepare.COLUMNS


def test_the_recent_test_does_not_change_the_historical_test_or_what_is_left_to_split():
    posts = numbered_posts(100)

    without = prepare_posts(posts, [3, 7])
    with_recent = prepare_posts(posts, [3, 7], recent_test_ids=[20, 40])

    assert ids(with_recent.test) == ids(without.test)
    assert len(with_recent.train) + len(with_recent.val) == len(without.train) + len(without.val) - 2


def test_a_copy_of_a_recent_test_post_is_removed_from_train_and_validation_and_the_test_post_stays():
    posts = make_posts(
        [
            (9001, "A recent question about sorting", ["python"], "api"),
            (-7, "  a RECENT question  about sorting ", ["python"], "teacher"),  # même titre normalisé
            (8, "Another title from the lab", ["java"], "lab1"),
            *[(10 + i, f"filler {i}", ["java"]) for i in range(10)],
            *numbered_rows(5, first_id=50),
        ]
    )

    dataset = prepare_posts(posts, [], recent_test_ids=[9001])

    assert ids(dataset.recent) == [9001]  # le post de l'API reste dans le test récent
    # Sa copie d'entraînement est retirée.
    assert -7 not in [*dataset.train["post_id"], *dataset.val["post_id"]]
    assert dataset.report["duplicates"] == 1


def test_a_recent_test_post_that_is_also_the_teachers_post_stays_in_the_test_whatever_the_order():
    rows = [
        (-7, "same question", ["python"], "teacher"),
        (9001, "Same  QUESTION", ["python"], "api"),
        *[(10 + i, f"filler {i}", ["java"]) for i in range(10)],
        *numbered_rows(5, first_id=50),
    ]

    for ordered in (rows, rows[::-1]):
        dataset = prepare_posts(make_posts(ordered), [], recent_test_ids=[9001])

        assert ids(dataset.recent) == [9001]
        assert -7 not in [*dataset.train["post_id"], *dataset.val["post_id"]]


def test_a_missing_recent_test_post_is_an_error():
    posts = numbered_posts(20)

    with pytest.raises(prepare.PrepareError, match="test récent"):
        prepare_posts(posts, [1], recent_test_ids=[2, 999])


def test_a_recent_test_post_without_tag_of_the_vocabulary_is_left_out_of_the_test_and_counted():
    posts = make_posts(
        [
            (1, "one", ["python"]),
            (2, "two", ["rare"]),
            (3, "three", ["python"]),
            (-2, "TWO", ["python"], "teacher"),  # même titre qu'un post du test récent
            *numbered_rows(10, first_id=10),
        ]
    )

    dataset = prepare.prepare_dataset(posts, [1], recent_test_ids=[2, 3], min_tag_examples=2)

    assert ids(dataset.recent) == [3]
    assert dataset.report["recent_without_vocabulary_tag"] == 1
    assert not {2, -2} & {*dataset.train["post_id"], *dataset.val["post_id"]}


def test_the_recent_test_keeps_the_copy_of_the_first_source_when_a_post_comes_twice():
    posts = make_posts(
        [
            (9001, "Frozen version of the title", ["python"], "api"),
            (9001, "Other version of the title", ["java"], "api"),
            *numbered_rows(10, first_id=10),
        ]
    )

    dataset = prepare_posts(posts, [], recent_test_ids=[9001])

    assert dataset.recent["title"].tolist() == ["Frozen version of the title"]


# --- le test récent dans le dataset écrit : fichier, révision, anciens datasets ---


def dataset_with_recent(seed=1):
    posts = make_posts(
        [
            (1, "Plain title", ["python"]),
            (2, "NA", ["null", "java"]),
            (9001, 'A recent title, with "quotes" and an accent é', ["c#"], "api"),
            (9002, "Another recent title", ["python", "java"], "api"),
            (-4, "another recent TITLE", ["python"], "teacher"),  # copie d'un post du test récent
            *numbered_rows(20, first_id=10, tags=("java",)),
            *numbered_rows(6, first_id=40, tags=("python", "null", "c#")),
        ]
    )
    posts.loc[posts["source"] == "api", "date"] = "2024-05-06T07:08:09Z"
    return prepare_posts(posts, [1, 2], seed=seed, recent_test_ids=[9001, 9002])


def test_the_recent_test_is_written_and_read_back_with_its_dates(tmp_path):
    dataset = dataset_with_recent()

    prepare.write_dataset(dataset, tmp_path)
    again = prepare.read_dataset(tmp_path)

    assert (tmp_path / "test_recent.jsonl").is_file()
    pd.testing.assert_frame_equal(again.recent, dataset.recent, check_dtype=False)
    assert again.recent["date"].tolist() == ["2024-05-06T07:08:09Z"] * 2
    assert again.recent["source"].tolist() == ["api", "api"]
    assert json.loads((tmp_path / "dataset.json").read_bytes())["counts"] == {
        "train": len(dataset.train),
        "val": len(dataset.val),
        "test": 2,
        "recent": 2,
    }


def test_a_dataset_without_recent_test_is_written_with_an_empty_recent_part(tmp_path):
    prepare.write_dataset(small_dataset(), tmp_path)

    assert (tmp_path / "test_recent.jsonl").read_bytes() == b""
    assert prepare.read_dataset(tmp_path).recent.empty


def test_the_revision_covers_the_recent_test():
    base = dataset_with_recent()
    posts = pd.concat([base.train, base.val, base.test, base.recent]).reset_index(drop=True)

    options = {"seed": base.seed}
    same = prepare_posts(posts, [1, 2], recent_test_ids=[9001, 9002], **options)
    posts.loc[posts["post_id"] == 9001, "title"] = "An edited recent title"
    edited = prepare_posts(posts, [1, 2], recent_test_ids=[9001, 9002], **options)
    fewer = prepare_posts(posts, [1, 2], recent_test_ids=[9001], **options)

    assert same.revision == base.revision
    assert edited.revision != base.revision
    assert fewer.revision != edited.revision


def test_a_recent_test_edited_after_writing_is_refused(tmp_path):
    prepare.write_dataset(dataset_with_recent(), tmp_path)
    path = tmp_path / "test_recent.jsonl"
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"title": "', b'"title": "Edited ', 1))
    assert path.read_bytes() != original

    with pytest.raises(prepare.PrepareError, match="révision"):
        prepare.read_dataset(tmp_path)


def test_a_dataset_with_its_recent_test_file_deleted_is_refused(tmp_path):
    prepare.write_dataset(dataset_with_recent(), tmp_path)
    (tmp_path / "test_recent.jsonl").unlink()

    with pytest.raises(prepare.PrepareError, match="test_recent.jsonl"):
        prepare.read_dataset(tmp_path)


def write_version_1(directory, dataset):
    """Un dataset tel que l'écrivait la version 1 (avant le test récent), sans passer par le code testé.

    La révision y est l'empreinte, dans l'ordre, des trois parties (`nom`, octet nul, contenu, octet
    nul) puis du vocabulaire.
    """
    directory.mkdir(parents=True)
    digest = hashlib.sha256()
    names = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test_historical.jsonl"}
    for name, filename in names.items():
        lines = [
            json.dumps(
                {
                    "post_id": int(post["post_id"]),
                    "date": None,
                    "title": post["title"],
                    "tags": list(post["tags"]),
                    "source": post["source"],
                },
                ensure_ascii=False,
            )
            for post in getattr(dataset, name).to_dict("records")
        ]
        content = "".join(f"{line}\n" for line in lines).encode("utf-8")
        (directory / filename).write_bytes(content)
        digest.update(f"{name}\0".encode() + content + b"\0")
    digest.update(json.dumps(dataset.vocabulary, ensure_ascii=False).encode("utf-8"))
    manifest = {
        "format_version": 1,
        "revision": f"sha256:{digest.hexdigest()}",
        "vocabulary": dataset.vocabulary,
        "seed": dataset.seed,
        "coverage": dataset.coverage,
        "counts": {name: len(getattr(dataset, name)) for name in names},
        "report": dataset.report,
    }
    (directory / "dataset.json").write_bytes(json.dumps(manifest).encode("utf-8"))
    return manifest["revision"]


def test_a_dataset_written_before_the_recent_test_is_still_readable_without_recent_test(tmp_path):
    dataset = small_dataset()
    revision = write_version_1(tmp_path / "old", dataset)

    again = prepare.read_dataset(tmp_path / "old")

    assert again.revision == revision  # la révision d'avant reste vérifiée, pas recalculée autrement
    assert again.recent.empty and list(again.recent.columns) == prepare.COLUMNS
    assert (again.min_tag_examples, again.excluded_tags) == (None, [])  # vocabulaire imposé
    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(getattr(again, name), getattr(dataset, name))


def test_a_dataset_of_the_old_format_edited_after_writing_is_still_refused(tmp_path):
    write_version_1(tmp_path / "old", small_dataset())
    path = tmp_path / "old" / "train.jsonl"
    path.write_bytes(path.read_bytes().replace(b'"title": "', b'"title": "Edited ', 1))

    with pytest.raises(prepare.PrepareError, match="révision"):
        prepare.read_dataset(tmp_path / "old")


def test_a_dataset_of_version_2_is_read_as_one_with_an_imposed_vocabulary(tmp_path):
    prepare.write_dataset(dataset_with_recent(), tmp_path)
    path = tmp_path / "dataset.json"
    manifest = json.loads(path.read_bytes())
    manifest["format_version"] = 2
    del manifest["min_tag_examples"], manifest["excluded_tags"]
    path.write_bytes(json.dumps(manifest).encode("utf-8"))

    again = prepare.read_dataset(tmp_path)

    assert (again.min_tag_examples, again.excluded_tags, len(again.recent)) == (None, [], 2)


def test_a_dataset_of_an_unknown_format_version_is_refused(tmp_path):
    prepare.write_dataset(small_dataset(), tmp_path)
    path = tmp_path / "dataset.json"
    manifest = json.loads(path.read_bytes())
    manifest["format_version"] = 4
    path.write_bytes(json.dumps(manifest).encode("utf-8"))

    with pytest.raises(prepare.PrepareError, match="version de format 4"):
        prepare.read_dataset(tmp_path)


def test_the_recent_test_file_has_unix_line_endings_on_every_platform(tmp_path):
    prepare.write_dataset(dataset_with_recent(), tmp_path)

    content = (tmp_path / "test_recent.jsonl").read_bytes()

    assert b"\r" not in content and content.endswith(b"\n") and content.count(b"\n") == 2


def test_a_damaged_api_cache_is_a_preparation_error(tmp_path):
    cache = write_cache(tmp_path / "cache", {"y2014:0": [api_post(7001, "A title", ["python"])]})
    with (cache / "pages.jsonl").open("ab") as file:
        file.write(b"{not json\n")

    with pytest.raises(prepare.PrepareError, match="pages.jsonl"):
        prepare.read_api_posts(cache)


# --- les nouveaux posts : 20 % réservés pour renouveler un jour le test récent ---------------------

ANCHOR = "2026-06-01T00:00:00Z"  # l'instant de départ de la collecte, donc la fin du test récent figé
AFTER = "2026-06-15T10:00:00Z"  # un post collecté depuis


def api_rows(first_id, count, date, tags=("python",)):
    rows = [(first_id + i, f"api question number {first_id + i}", list(tags), "api") for i in range(count)]
    posts = make_posts(rows)
    posts["date"] = date
    return posts


def with_reserve(posts, **options):
    options.setdefault("reserve_after", ANCHOR)
    return prepare_posts(posts, [], **options)


def reserved_ids(dataset):
    return set(dataset.reserved["post_ids"])


def test_about_a_fifth_of_the_new_posts_are_kept_out_of_training_and_validation():
    old = numbered_posts(50, first_id=1)
    new = api_rows(10_000, 1000, AFTER)

    dataset = with_reserve(pd.concat([old, new], ignore_index=True))

    reserved = reserved_ids(dataset)
    assert 150 <= len(reserved) <= 250  # 20 % de 1 000, au hasard du hachage
    assert reserved <= set(range(10_000, 11_000))
    assert dataset.reserved["count"] == len(reserved)
    assert dataset.reserved["fraction"] == prepare.DEFAULT_RESERVE_FRACTION == 0.2
    assert dataset.reserved["after"] == ANCHOR
    kept = set(ids(dataset.train)) | set(ids(dataset.val))
    assert not reserved & kept
    assert kept == set(range(1, 51)) | (set(range(10_000, 11_000)) - reserved)
    for part in (dataset.test, dataset.recent):
        assert not reserved & set(ids(part))


def test_the_reserved_posts_are_the_same_whatever_the_order_the_seed_or_the_other_posts():
    new = api_rows(10_000, 400, AFTER)
    more = api_rows(20_000, 400, AFTER)

    first = with_reserve(new, seed=1)
    shuffled = with_reserve(new.sample(frac=1, random_state=3), seed=2)
    grown = with_reserve(pd.concat([new, more], ignore_index=True))

    assert reserved_ids(first) == reserved_ids(shuffled)
    assert reserved_ids(first) <= reserved_ids(grown)  # un post réservé le reste quand d'autres arrivent
    assert reserved_ids(grown) - reserved_ids(first) <= set(range(20_000, 20_400))


def test_only_posts_collected_after_the_starting_moment_are_reserved():
    lab1 = numbered_posts(200, first_id=1)
    before = api_rows(1_000, 200, "2026-05-31T23:59:59Z")
    at_the_anchor = api_rows(2_000, 200, ANCHOR)  # le test récent s'arrête à cet instant, inclus
    teacher = make_posts([(-i, f"teacher question {i}", ["python"], "teacher") for i in range(1, 201)])
    new = api_rows(10_000, 200, AFTER)

    dataset = with_reserve(pd.concat([lab1, before, at_the_anchor, teacher, new], ignore_index=True))

    assert reserved_ids(dataset) <= set(range(10_000, 10_200)) and reserved_ids(dataset)


def test_the_frozen_recent_test_is_left_as_it_is_even_if_its_posts_look_new():
    new = api_rows(10_000, 300, AFTER)
    frozen = [int(post_id) for post_id in new["post_id"][:60]]

    dataset = with_reserve(new, recent_test_ids=frozen)

    assert ids(dataset.recent) == frozen  # le test récent n'est ni réduit ni tiré de nouveau
    assert not set(frozen) & reserved_ids(dataset)


def test_a_copy_of_a_reserved_post_is_not_trained_on():
    posts = pd.concat(
        [
            numbered_posts(30),
            api_rows(10_000, 300, AFTER),
            make_posts([(-1, "API QUESTION number 10000", ["python"], "teacher")]),  # copie du titre
        ],
        ignore_index=True,
    )

    dataset = with_reserve(posts, reserve_fraction=1.0)

    assert reserved_ids(dataset) == set(range(10_000, 10_300))
    assert -1 not in [*dataset.train["post_id"], *dataset.val["post_id"]]


def test_without_a_starting_moment_nothing_is_reserved():
    new = api_rows(10_000, 100, AFTER)

    dataset = prepare_posts(new, [])

    assert dataset.reserved is None
    assert len(dataset.train) + len(dataset.val) == 100


def test_the_reserved_fraction_is_a_parameter_from_none_to_all():
    posts = pd.concat([numbered_posts(30), api_rows(10_000, 100, AFTER)], ignore_index=True)

    none = with_reserve(posts, reserve_fraction=0.0)
    everything = with_reserve(posts, reserve_fraction=1.0)

    assert reserved_ids(none) == set() and none.reserved["count"] == 0
    assert len(none.train) + len(none.val) == 130
    assert reserved_ids(everything) == set(range(10_000, 10_100))
    for fraction in (-0.1, 1.5):
        with pytest.raises(prepare.PrepareError, match="réserv"):
            with_reserve(posts, reserve_fraction=fraction)


def test_a_post_that_is_only_reserved_does_not_enter_the_vocabulary():
    old = numbered_posts(30, first_id=1)  # python
    new = api_rows(10_000, 40, AFTER, tags=("only-in-new-posts",))

    dataset = with_reserve(pd.concat([old, new], ignore_index=True), reserve_fraction=1.0)

    assert dataset.vocabulary == ["python"]


def test_the_reserve_is_written_in_the_manifest_and_read_back(tmp_path):
    dataset = with_reserve(pd.concat([numbered_posts(30), api_rows(10_000, 300, AFTER)], ignore_index=True))

    prepare.write_dataset(dataset, tmp_path)

    manifest = json.loads((tmp_path / "dataset.json").read_bytes())
    assert manifest["format_version"] == 3  # le format ne change pas : une clé de plus, facultative
    assert manifest["reserved"] == {
        "fraction": 0.2,
        "after": ANCHOR,
        "count": len(dataset.reserved["post_ids"]),
        "post_ids": sorted(dataset.reserved["post_ids"]),
    }
    assert prepare.read_dataset(tmp_path).reserved == manifest["reserved"]
    assert prepare.read_dataset(tmp_path).revision == dataset.revision


def test_a_dataset_manifest_without_the_reserve_is_still_readable(tmp_path):
    prepare.write_dataset(small_dataset(), tmp_path)
    path = tmp_path / "dataset.json"
    manifest = json.loads(path.read_bytes())
    manifest.pop("reserved", None)
    path.write_bytes(json.dumps(manifest).encode("utf-8"))

    again = prepare.read_dataset(tmp_path)

    assert again.reserved is None and again.revision == manifest["revision"]


def test_a_dataset_without_reserve_has_the_same_revision_as_before_the_reserve_existed():
    posts = numbered_posts(60)

    assert prepare_posts(posts, [1, 2]).revision == prepare_posts(posts, [1, 2], reserve_after=None).revision
    assert prepare_posts(posts, [1, 2]).reserved is None
