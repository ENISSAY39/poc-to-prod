"""Le chargeur commun (ADR-0007) : `load_artifact(dossier)` lit le manifeste et rend un suggesteur.

Les artefacts sont minuscules, créés dans `tmp_path` avec le vrai code de sauvegarde. Aucun
téléchargement, aucun GPU.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from tiny_bert import save_tiny_bert

from tag_suggest.models import ArtifactError, load_artifact
from tag_suggest.models.artifact import read_manifest
from tag_suggest.models.classic import ClassicSuggester

VOCABULARY = ["python", "java", "c#"]
TRAIN_TITLES = [
    "how to sort a list in python",
    "python dictionary comprehension",
    "java generics wildcard",
    "java stream filter",
    "c# linq group by",
    "c# async await task",
    "python or java for beginners",
    "reading a file in c#",
]
TRAIN_TAGS = [["python"], ["python"], ["java"], ["java"], ["c#"], ["c#"], ["python", "java"], ["c#"]]


@pytest.fixture
def classic_model() -> ClassicSuggester:
    return ClassicSuggester(VOCABULARY, C_grid=(1,)).fit(TRAIN_TITLES, TRAIN_TAGS, TRAIN_TITLES, TRAIN_TAGS)


@pytest.fixture
def classic_dir(tmp_path: Path, classic_model: ClassicSuggester) -> Path:
    directory = tmp_path / "classic"
    classic_model.save(directory)
    return directory


def edit_manifest(directory: Path, **changes) -> None:
    """Modifie le manifeste ; une valeur `...` supprime le champ."""
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is ...:
            del manifest[key]
        else:
            manifest[key] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_classic_artifact_loads_and_suggests_like_the_trained_model(classic_dir, classic_model):
    suggester = load_artifact(classic_dir)

    titles = ["sorting a python list", "java stream", "linq in c#"]
    assert suggester.vocabulary == VOCABULARY
    assert suggester.suggest(titles, k=2) == classic_model.suggest(titles, k=2)


def test_suggestions_are_sorted_by_decreasing_score(classic_dir):
    suggestion = load_artifact(classic_dir).suggest(["python list"], k=3)[0]

    assert len(suggestion) == 3
    scores = [score for _, score in suggestion]
    assert scores == sorted(scores, reverse=True)
    assert {tag for tag, _ in suggestion} == set(VOCABULARY)


def test_manifest_describes_the_artifact(classic_dir):
    manifest = json.loads((classic_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["format_version"] == 1
    assert manifest["type"] == "classic"
    assert manifest["vocabulary"] == VOCABULARY
    assert {"python", "scikit-learn"} <= set(manifest["libraries"])
    assert manifest["trained_at"]
    assert "git_commit" in manifest
    assert not (classic_dir / "tags.json").exists()


def test_loading_the_classic_artifact_does_not_import_torch(classic_dir):
    code = (
        "import sys\n"
        "from tag_suggest.models import load_artifact\n"
        f"load_artifact({str(classic_dir)!r}).suggest(['python'], 1)\n"
        "assert 'torch' not in sys.modules, 'torch a été importé'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# --- refus : chaque cas lève ArtifactError avec un message qui dit quoi corriger ---


def test_directory_without_manifest_is_refused(classic_dir):
    (classic_dir / "manifest.json").unlink()

    with pytest.raises(ArtifactError, match="manifest.json"):
        load_artifact(classic_dir)


def test_missing_directory_is_refused(tmp_path):
    with pytest.raises(ArtifactError, match="manifest.json"):
        load_artifact(tmp_path / "nope")


def test_manifest_that_is_not_json_is_refused(classic_dir):
    (classic_dir / "manifest.json").write_text("{pas du json", encoding="utf-8")

    with pytest.raises(ArtifactError, match="JSON"):
        load_artifact(classic_dir)


def test_manifest_that_is_not_an_object_is_refused(classic_dir):
    (classic_dir / "manifest.json").write_text("[1, 2]", encoding="utf-8")

    with pytest.raises(ArtifactError, match="objet JSON"):
        load_artifact(classic_dir)


@pytest.mark.parametrize("field", ["type", "vocabulary", "libraries", "trained_at", "git_commit"])
def test_manifest_with_a_missing_field_is_refused(classic_dir, field):
    edit_manifest(classic_dir, **{field: ...})

    with pytest.raises(ArtifactError, match=field):
        load_artifact(classic_dir)


def test_manifest_with_a_malformed_vocabulary_is_refused(classic_dir):
    edit_manifest(classic_dir, vocabulary="python")

    with pytest.raises(ArtifactError, match="vocabulary"):
        load_artifact(classic_dir)


def test_unknown_model_type_is_refused(classic_dir):
    edit_manifest(classic_dir, type="gpt")

    with pytest.raises(ArtifactError, match="gpt"):
        load_artifact(classic_dir)


def test_unknown_format_version_is_refused(classic_dir):
    edit_manifest(classic_dir, format_version=99)

    with pytest.raises(ArtifactError, match="99"):
        load_artifact(classic_dir)


def test_manifest_without_format_version_is_refused(classic_dir):
    edit_manifest(classic_dir, format_version=...)

    with pytest.raises(ArtifactError, match="format_version"):
        load_artifact(classic_dir)


def test_other_minor_version_of_scikit_learn_is_refused(classic_dir):
    import sklearn

    major, minor, *_ = sklearn.__version__.split(".")
    other = f"{major}.{int(minor) + 1}.0"
    edit_manifest(classic_dir, libraries={"python": "3.12.0", "scikit-learn": other})

    with pytest.raises(ArtifactError, match=rf"scikit-learn {other}"):
        load_artifact(classic_dir)


def test_other_patch_version_of_scikit_learn_is_accepted(classic_dir):
    import sklearn

    major, minor, *_ = sklearn.__version__.split(".")
    edit_manifest(classic_dir, libraries={"python": "3.12.0", "scikit-learn": f"{major}.{minor}.99"})

    assert load_artifact(classic_dir).vocabulary == VOCABULARY


def test_classic_artifact_without_its_model_file_is_refused(classic_dir):
    (classic_dir / "model.joblib").unlink()

    with pytest.raises(ArtifactError, match="model.joblib"):
        load_artifact(classic_dir)


# --- BERT : config minuscule initialisée au hasard et tokenizer construit localement ---


@pytest.fixture
def bert_dir(tmp_path: Path) -> Path:
    from tag_suggest.models.artifact import write_manifest

    directory = tmp_path / "bert"
    save_tiny_bert(directory, VOCABULARY)
    write_manifest(directory, "bert", VOCABULARY, ["transformers", "torch"])
    return directory


def test_bert_artifact_loads_and_suggests(bert_dir):
    import torch
    from transformers import AutoTokenizer, BertForSequenceClassification

    title = "how to list java"
    suggester = load_artifact(bert_dir)

    # Référence calculée sans passer par le chargeur : sigmoïde des logits du modèle sauvé.
    model = BertForSequenceClassification.from_pretrained(bert_dir).eval()
    with torch.no_grad():
        logits = model(**AutoTokenizer.from_pretrained(bert_dir)([title], return_tensors="pt")).logits
    expected = dict(zip(VOCABULARY, torch.sigmoid(logits)[0].tolist()))

    assert suggester.vocabulary == VOCABULARY
    suggestion = suggester.suggest([title], k=2)[0]
    assert len(suggestion) == 2
    assert [score for _, score in suggestion] == sorted((score for _, score in suggestion), reverse=True)
    for tag, score in suggestion:
        assert score == pytest.approx(expected[tag], abs=1e-4)


def test_bert_labels_that_differ_from_the_manifest_vocabulary_are_refused(bert_dir):
    edit_manifest(bert_dir, vocabulary=["python", "c#", "java"])  # mêmes tags, autre ordre

    with pytest.raises(ArtifactError, match="id2label"):
        load_artifact(bert_dir)


def test_bert_config_with_other_labels_is_refused(bert_dir):
    config_path = bert_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["id2label"]["2"] = "rust"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ArtifactError, match="id2label"):
        load_artifact(bert_dir)


def test_bert_artifact_without_config_is_refused(bert_dir):
    (bert_dir / "config.json").unlink()

    with pytest.raises(ArtifactError, match="config.json"):
        load_artifact(bert_dir)


# --- révision des données : champ facultatif du manifeste (ADR-0016) ---


def test_manifest_without_data_revision_still_loads(classic_dir):
    # Les artefacts publiés avant ce champ n'en ont pas.
    edit_manifest(classic_dir, data_revision=...)

    assert "data_revision" not in json.loads((classic_dir / "manifest.json").read_text(encoding="utf-8"))
    assert load_artifact(classic_dir).vocabulary == VOCABULARY
    assert read_manifest(classic_dir).data_revision is None


def test_saving_a_model_notes_the_revision_of_its_data(tmp_path, classic_model):
    classic_model.save(tmp_path / "with", data_revision="sha256:abc123")
    classic_model.save(tmp_path / "without")

    assert read_manifest(tmp_path / "with").data_revision == "sha256:abc123"
    assert read_manifest(tmp_path / "without").data_revision is None
    assert load_artifact(tmp_path / "with").vocabulary == VOCABULARY


def test_manifest_with_a_data_revision_that_is_not_text_is_refused(classic_dir):
    edit_manifest(classic_dir, data_revision=42)

    with pytest.raises(ArtifactError, match="data_revision"):
        load_artifact(classic_dir)


def test_bert_artifact_notes_the_revision_of_its_data(tmp_path):
    from tag_suggest.models.artifact import write_manifest

    directory = tmp_path / "bert"
    save_tiny_bert(directory, VOCABULARY)
    write_manifest(directory, "bert", VOCABULARY, ["transformers", "torch"], data_revision="sha256:abc123")

    assert read_manifest(directory).data_revision == "sha256:abc123"
    assert load_artifact(directory).vocabulary == VOCABULARY
