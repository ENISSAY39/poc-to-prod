"""Lecture du CSV, vocabulaire de tags et split, sur de petites données écrites pour le test."""

import pandas as pd
import pytest

from tag_suggest import data

HEADER = "post_id,tag_name,tag_id,tag_position,title\n"


def write_csv(path, rows):
    path.write_text(HEADER + "".join(f"{row}\n" for row in rows), encoding="utf-8")
    return path


def make_posts(tag_lists):
    return pd.DataFrame(
        {
            "post_id": range(len(tag_lists)),
            "title": [f"title {i}" for i in range(len(tag_lists))],
            "tags": tag_lists,
        }
    )


def test_load_posts_groups_rows_by_post_in_tag_position_order(tmp_path):
    path = write_csv(
        tmp_path / "posts.csv",
        ["2,c,1,0,Second", "1,linux,2,1,First", "1,bash,3,0,First"],
    )

    posts = data.load_posts(path)

    assert posts.to_dict("records") == [
        {"post_id": 1, "title": "First", "tags": ["bash", "linux"]},
        {"post_id": 2, "title": "Second", "tags": ["c"]},
    ]


def test_load_posts_reads_null_and_na_as_text(tmp_path):
    path = write_csv(tmp_path / "posts.csv", ["1,null,1,0,NA"])

    posts = data.load_posts(path)

    assert posts["tags"].tolist() == [["null"]]
    assert posts["title"].tolist() == ["NA"]


def test_vocabulary_is_ordered_by_number_of_posts_then_alphabetically():
    posts = make_posts([["z", "b"], ["z", "a"], ["z"]])

    assert data.build_vocabulary(posts, 10) == ["z", "a", "b"]
    assert data.build_vocabulary(posts, 2) == ["z", "a"]


def test_vocabulary_counts_a_tag_once_per_post():
    posts = make_posts([["a", "a", "a"], ["b"], ["b"]])

    assert data.build_vocabulary(posts, 1) == ["b"]


def test_restrict_removes_unknown_tags_and_posts_left_without_tag():
    posts = make_posts([["a", "x", "b"], ["x"], ["b"]])

    restricted = data.restrict_to_vocabulary(posts, ["b", "a"])

    assert restricted["post_id"].tolist() == [0, 2]
    assert restricted["tags"].tolist() == [["a", "b"], ["b"]]


def test_split_is_80_10_10_without_overlap():
    posts = make_posts([["a"]] * 100)

    train, val, test = data.split_posts(posts, seed=1)

    assert (len(train), len(val), len(test)) == (80, 10, 10)
    ids = [*train["post_id"], *val["post_id"], *test["post_id"]]
    assert sorted(ids) == list(range(100))


def test_split_depends_only_on_the_seed():
    posts = make_posts([["a"]] * 100)

    first = data.split_posts(posts, seed=1)
    again = data.split_posts(posts, seed=1)
    other = data.split_posts(posts, seed=2)

    for part, same in zip(first, again):
        assert part["post_id"].tolist() == same["post_id"].tolist()
    assert first[2]["post_id"].tolist() != other[2]["post_id"].tolist()


def test_load_dataset_reports_the_coverage_of_the_vocabulary(tmp_path):
    rows = [f"{i},python,1,0,Title {i}" for i in range(8)]
    rows += ["8,rare,2,0,Title 8", "9,other,3,0,Title 9"]
    path = write_csv(tmp_path / "posts.csv", rows)

    dataset = data.load_dataset(path, vocabulary_size=1)

    assert dataset.vocabulary == ["python"]
    assert dataset.coverage == pytest.approx(0.8)
    assert len(dataset.train) + len(dataset.val) + len(dataset.test) == 8
