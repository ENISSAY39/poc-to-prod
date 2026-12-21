"""Le BERT servi en ONNX (type `bert-onnx`), par le chargeur commun et avec un modèle minuscule."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from tiny_onnx import MAX_LENGTH, VOCABULARY, VOCABULARY_SHA256, save_tiny_onnx, seen_shape

from tag_suggest.models import ArtifactError, load_artifact
from tag_suggest.models.onnx_bert import vocabulary_sha256


def sigmoid(logit: float) -> float:
    return 1 / (1 + math.exp(-logit))


@pytest.fixture
def onnx_dir(tmp_path: Path) -> Path:
    return save_tiny_onnx(tmp_path / "bert")


# --- suggestions -----------------------------------------------------------------------------


def test_suggestions_are_the_sigmoid_of_the_logits_by_decreasing_score(onnx_dir):
    suggester = load_artifact(onnx_dir)

    # snake + bean : 2 pour python, 3 pour java, -1 pour c#.
    (suggestion,) = suggester.suggest(["Snake bean"], k=3)

    assert suggester.vocabulary == VOCABULARY
    assert [tag for tag, _ in suggestion] == ["java", "python", "c#"]
    assert [score for _, score in suggestion] == pytest.approx([sigmoid(3), sigmoid(2), sigmoid(-1)])


def test_k_keeps_the_best_tags_and_may_exceed_the_vocabulary(onnx_dir):
    suggester = load_artifact(onnx_dir)

    assert [tag for tag, _ in suggester.suggest(["snake"], k=1)[0]] == ["python"]
    assert [tag for tag, _ in suggester.suggest(["snake"], k=10)[0]] == ["python", "java", "c#"]


def test_equal_scores_keep_the_order_of_the_vocabulary(onnx_dir):
    (suggestion,) = load_artifact(onnx_dir).suggest(["mot inconnu"], k=3)

    assert suggestion == [("python", 0.5), ("java", 0.5), ("c#", 0.5)]


def test_no_title_gives_no_suggestion(onnx_dir):
    assert load_artifact(onnx_dir).suggest([], k=3) == []


def test_titles_keep_their_order_and_padding_does_not_change_the_scores(onnx_dir):
    suggester = load_artifact(onnx_dir)
    titles = ["snake", "bean bean bean x", "sharp", "snake snake"] * 5  # plus de deux paquets

    suggestions = suggester.suggest(titles, k=3)

    best = [suggestion[0] for suggestion in suggestions]
    assert [tag for tag, _ in best] == ["python", "java", "c#", "python"] * 5
    assert [score for _, score in best] == pytest.approx(
        [sigmoid(2), sigmoid(9), sigmoid(1.5), sigmoid(4)] * 5
    )


# --- mémoire : forme des paquets donnés au modèle ----------------------------------------------


def test_the_model_never_gets_more_than_4_titles_at_once(tmp_path):
    suggester = load_artifact(save_tiny_onnx(tmp_path / "bert", shape_probe=True))

    shapes = [seen_shape(s) for s in suggester.suggest(["snake"] * 19, k=3)]

    assert [titles for titles, _ in shapes] == [4] * 16 + [3] * 3


def test_titles_are_padded_to_the_longest_of_their_group_and_cut_at_max_length(tmp_path):
    # Le tokenizer sauvé rembourre à 64 et coupe à 3 : ses réglages ne doivent pas être repris.
    suggester = load_artifact(save_tiny_onnx(tmp_path / "bert", shape_probe=True))

    def tokens(*titles):
        return {seen_shape(s)[1] for s in suggester.suggest(titles, k=3)}

    assert tokens("snake") == {3}  # [CLS] snake [SEP]
    assert tokens("snake", "snake bean sharp") == {5}
    assert tokens("snake " * 50) == {MAX_LENGTH}


# --- refus -------------------------------------------------------------------------------------


def test_the_vocabulary_fingerprint_is_the_one_of_the_contract():
    assert vocabulary_sha256(VOCABULARY) == VOCABULARY_SHA256
    # sha256sum du texte UTF-8 `["c#", "é"]` : les accents ne sont pas échappés.
    expected = "794efd8d3db658f9ff27ef0f880a227ea92f175ec9f94d8d233fd8e692cc4b22"
    assert vocabulary_sha256(["c#", "é"]) == expected


@pytest.mark.parametrize("name", ["model.onnx", "tokenizer.json"])
def test_a_missing_file_is_refused(onnx_dir, name):
    (onnx_dir / name).unlink()

    with pytest.raises(ArtifactError, match=f"{name} est absent"):
        load_artifact(onnx_dir)


@pytest.mark.parametrize("name", ["model.onnx", "tokenizer.json"])
def test_an_unreadable_file_is_refused(onnx_dir, name):
    (onnx_dir / name).write_bytes(b"version https://git-lfs.github.com/spec/v1\n")

    with pytest.raises(ArtifactError, match=f"{name} est illisible"):
        load_artifact(onnx_dir)


def test_another_vocabulary_of_the_same_size_is_refused(onnx_dir):
    edit_vocabulary(onnx_dir, ["java", "python", "c#"])  # mêmes tags, autre ordre

    with pytest.raises(ArtifactError, match="vocabulary_sha256 ne correspond pas"):
        load_artifact(onnx_dir)


def test_a_model_without_vocabulary_fingerprint_is_refused(tmp_path):
    directory = save_tiny_onnx(tmp_path / "bert", metadata={"max_length": "8"})

    with pytest.raises(ArtifactError, match="vocabulary_sha256 est absente"):
        load_artifact(directory)


@pytest.mark.parametrize("max_length", [None, "", "long", "0", "-3"])
def test_a_model_without_a_usable_max_length_is_refused(tmp_path, max_length):
    metadata = {"vocabulary_sha256": VOCABULARY_SHA256}
    if max_length is not None:
        metadata["max_length"] = max_length
    directory = save_tiny_onnx(tmp_path / "bert", metadata=metadata)

    with pytest.raises(ArtifactError, match="max_length"):
        load_artifact(directory)


def test_a_model_whose_output_has_another_size_than_the_vocabulary_is_refused(tmp_path):
    vocabulary = ["python", "java", "c#", "rust"]  # le modèle ne rend que 3 logits
    metadata = {"vocabulary_sha256": vocabulary_sha256(vocabulary), "max_length": "8"}
    directory = save_tiny_onnx(tmp_path / "bert", metadata=metadata)
    edit_vocabulary(directory, vocabulary)

    with pytest.raises(ArtifactError, match="4 tags"):
        load_artifact(directory)


def edit_vocabulary(directory: Path, vocabulary: list[str]) -> None:
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**manifest, "vocabulary": vocabulary}), encoding="utf-8")


# --- sans torch ----------------------------------------------------------------------------------


def test_loading_and_suggesting_imports_neither_torch_nor_transformers(onnx_dir):
    code = (
        "import sys\n"
        "from tag_suggest.models import load_artifact\n"
        f"load_artifact({str(onnx_dir)!r}).suggest(['snake'], 1)\n"
        "loaded = {'torch', 'transformers'} & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
