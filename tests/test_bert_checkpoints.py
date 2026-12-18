"""Entraînement de BERT : checkpoints à chaque epoch et reprise (ADR-0008).

Le seam est l'entraînement : `BertSuggester.fit(..., checkpoint_dir=..., resume=...)`. Le modèle est
un BERT minuscule initialisé au hasard (tests/tiny_bert.py), sur CPU, sans téléchargement. Le F1 de
validation est scripté pour contrôler quelle epoch est la meilleure, et une exception levée au moment
de l'évaluation simule un plantage au milieu d'une epoch.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from tiny_bert import save_tiny_bert

from tag_suggest.models import bert as bert_module
from tag_suggest.models import load_artifact
from tag_suggest.models.artifact import read_manifest
from tag_suggest.models.bert import BertSuggester, Hyperparameters
from tag_suggest.models.checkpoints import BEST_FILE, LAST_FILE, CheckpointError

VOCABULARY = ["python", "java", "c#"]
TRAIN_TITLES = [
    "how to sort a list in python",
    "python list",
    "java stream",
    "how to java stream a list",
    "c# async file",
    "how to c# sort a list",
    "python or java",
    "a file in c#",
]
TRAIN_TAGS = [["python"], ["python"], ["java"], ["java"], ["c#"], ["c#"], ["python", "java"], ["c#"]]
VAL_TITLES = ["python sort", "java list", "c# file"]
VAL_TAGS = [["python"], ["java"], ["c#"]]
SCORES = [0.1, 0.2, 0.3]  # F1 de validation qui progresse à chaque epoch


class Crash(Exception):
    """Plantage simulé."""


@pytest.fixture(scope="module")
def pretrained(tmp_path_factory) -> str:
    directory = tmp_path_factory.mktemp("tiny") / "bert"
    save_tiny_bert(directory, VOCABULARY)
    return str(directory)


@pytest.fixture
def make_model(pretrained):
    def make(seed: int = 42, vocabulary: list[str] = VOCABULARY, **overrides) -> BertSuggester:
        tiny = {"pretrained": pretrained, "max_epochs": 3, "batch_size": 3, "max_length": 8}
        return BertSuggester(vocabulary, seed, Hyperparameters(**(tiny | overrides)))

    return make


@pytest.fixture
def script_f1(monkeypatch):
    """Impose le F1 de validation de chaque epoch ; `crash_at=n` plante à la n-ième évaluation."""

    def script(scores: list[float], crash_at: int | None = None, on_call=None) -> None:
        calls = iter(range(1, 100))

        def fake_f1(true_tags, suggested, k):
            call = next(calls)
            if on_call:
                on_call(call)
            if call == crash_at:
                raise Crash(f"plantage pendant l'epoch {call}")
            return scores[call - 1]

        monkeypatch.setattr(bert_module.metrics, "f1_micro", fake_f1)

    return script


def train(model: BertSuggester, checkpoint_dir: Path | None = None, resume: bool = False) -> BertSuggester:
    return model.fit(
        TRAIN_TITLES, TRAIN_TAGS, VAL_TITLES, VAL_TAGS, checkpoint_dir=checkpoint_dir, resume=resume
    )


def final_weights(model: BertSuggester, directory: Path) -> dict[str, torch.Tensor]:
    """Les poids de l'artefact que `save` produit (la forme sous laquelle le modèle sort de fit)."""
    model.save(directory)
    return load_file(directory / "model.safetensors")


def assert_same_weights(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    assert a.keys() == b.keys()
    different = [name for name in a if not torch.equal(a[name], b[name])]
    assert not different, f"poids différents : {different}"


def digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


# --- reprise ---


@pytest.mark.parametrize("interrupted_epoch", [1, 2])
def test_resumed_training_gives_the_same_weights_as_an_uninterrupted_one(
    make_model, script_f1, tmp_path, interrupted_epoch
):
    script_f1(SCORES)
    straight = train(make_model())

    # Plantage à l'évaluation de l'epoch suivante : le dernier checkpoint est celui de `interrupted_epoch`.
    checkpoints = tmp_path / "checkpoints"
    script_f1(SCORES, crash_at=interrupted_epoch + 1)
    with pytest.raises(Crash):
        train(make_model(), checkpoints)
    script_f1(SCORES[interrupted_epoch:])
    resumed = train(make_model(), checkpoints, resume=True)

    assert_same_weights(final_weights(resumed, tmp_path / "a"), final_weights(straight, tmp_path / "b"))
    assert resumed.summary() == straight.summary()
    assert resumed.summary()["val_f1_micro_by_epoch"] == {"1": 0.1, "2": 0.2, "3": 0.3}


def test_resumed_training_keeps_the_best_epoch_reached_before_the_interruption(
    make_model, script_f1, tmp_path
):
    scores = [0.5, 0.4, 0.3]  # la meilleure epoch est la première, avant le plantage
    script_f1(scores)
    straight = train(make_model())

    checkpoints = tmp_path / "checkpoints"
    script_f1(scores, crash_at=3)
    with pytest.raises(Crash):
        train(make_model(), checkpoints)
    script_f1(scores[2:])
    resumed = train(make_model(), checkpoints, resume=True)

    assert resumed.best_epoch == straight.best_epoch == 1
    assert_same_weights(final_weights(resumed, tmp_path / "a"), final_weights(straight, tmp_path / "b"))


def test_a_crash_while_writing_a_checkpoint_does_not_corrupt_the_last_one(
    make_model, script_f1, tmp_path, monkeypatch
):
    script_f1(SCORES)
    straight = train(make_model())

    real_save = torch.save

    def crashing_save(obj, f, *args, **kwargs):
        if isinstance(obj, dict) and obj.get("epoch") == 2:  # le checkpoint « dernier » de l'epoch 2
            f.write(b"debut d'ecriture")
            raise Crash("plantage pendant l'écriture")
        real_save(obj, f, *args, **kwargs)

    checkpoints = tmp_path / "checkpoints"
    script_f1(SCORES)
    with monkeypatch.context() as patch, pytest.raises(Crash):
        patch.setattr(torch, "save", crashing_save)
        train(make_model(), checkpoints)

    script_f1(SCORES[1:])  # le dernier checkpoint valide est celui de l'epoch 1
    resumed = train(make_model(), checkpoints, resume=True)

    assert_same_weights(final_weights(resumed, tmp_path / "a"), final_weights(straight, tmp_path / "b"))


def test_resume_without_a_checkpoint_starts_from_scratch(make_model, script_f1, tmp_path):
    script_f1(SCORES)
    straight = train(make_model())

    script_f1(SCORES)
    resumed = train(make_model(), tmp_path / "empty", resume=True)

    assert_same_weights(final_weights(resumed, tmp_path / "a"), final_weights(straight, tmp_path / "b"))


def test_writing_checkpoints_does_not_change_the_training(make_model, script_f1, tmp_path):
    script_f1(SCORES)
    without = train(make_model())
    script_f1(SCORES)
    with_checkpoints = train(make_model(), tmp_path / "checkpoints")

    assert_same_weights(
        final_weights(with_checkpoints, tmp_path / "a"), final_weights(without, tmp_path / "b")
    )
    assert (tmp_path / "checkpoints" / LAST_FILE).exists()
    assert (tmp_path / "checkpoints" / BEST_FILE).exists()


# --- refus d'une reprise dont la configuration diffère ---


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"seed": 7}, "seed"),
        ({"encoder_learning_rate": 1e-4}, "encoder_learning_rate"),
        ({"batch_size": 2}, "batch_size"),
        ({"vocabulary": ["python", "java"]}, "vocabulaire"),
    ],
)
def test_resume_is_refused_when_the_configuration_differs(
    make_model, script_f1, tmp_path, changes, named
):
    checkpoints = tmp_path / "checkpoints"
    script_f1(SCORES, crash_at=2)
    with pytest.raises(Crash):
        train(make_model(), checkpoints)
    last_before = digest(checkpoints / LAST_FILE)

    with pytest.raises(CheckpointError, match=named):
        train(make_model(**changes), checkpoints, resume=True)
    assert digest(checkpoints / LAST_FILE) == last_before


def test_resume_is_refused_when_the_training_data_differs(make_model, script_f1, tmp_path):
    checkpoints = tmp_path / "checkpoints"
    script_f1(SCORES, crash_at=2)
    with pytest.raises(Crash):
        train(make_model(), checkpoints)

    with pytest.raises(CheckpointError, match="données"):
        make_model().fit(
            TRAIN_TITLES[:-1], TRAIN_TAGS[:-1], VAL_TITLES, VAL_TAGS, checkpoint_dir=checkpoints, resume=True
        )


# --- meilleur checkpoint et artefact ---


def test_best_checkpoint_changes_only_when_the_validation_f1_progresses(make_model, script_f1, tmp_path):
    checkpoints = tmp_path / "checkpoints"
    best_after_epoch: dict[int, str | None] = {}
    # La n-ième évaluation a lieu après l'entraînement de l'epoch n, avant l'écriture de ses checkpoints :
    # le meilleur checkpoint qu'elle voit est donc celui de l'epoch n - 1.
    script_f1(
        [0.5, 0.4, 0.6],
        on_call=lambda call: best_after_epoch.update({call - 1: digest(checkpoints / BEST_FILE)}),
    )
    train(make_model(), checkpoints)
    best_after_epoch[3] = digest(checkpoints / BEST_FILE)

    assert best_after_epoch[0] is None
    assert best_after_epoch[1] is not None
    assert best_after_epoch[2] == best_after_epoch[1]  # 0,4 < 0,5 : inchangé
    assert best_after_epoch[3] != best_after_epoch[2]  # 0,6 > 0,5 : remplacé


def test_the_final_artifact_comes_from_the_best_checkpoint(make_model, script_f1, tmp_path):
    checkpoints = tmp_path / "checkpoints"
    script_f1([0.5, 0.4, 0.3])  # la meilleure epoch est la première
    model = train(make_model(), checkpoints)

    best = torch.load(checkpoints / BEST_FILE, map_location="cpu", weights_only=True)
    last = torch.load(checkpoints / LAST_FILE, map_location="cpu", weights_only=False)["model"]
    artifact = final_weights(model, tmp_path / "artifact")

    assert model.best_epoch == 1
    assert_same_weights({name: artifact[name] for name in best}, best)
    assert any(not torch.equal(artifact[name], last[name]) for name in best)  # != poids de l'epoch 3
    # L'artefact est autonome : il se charge sans les checkpoints, qui n'y sont pas copiés.
    assert load_artifact(tmp_path / "artifact").vocabulary == VOCABULARY
    assert not {LAST_FILE, BEST_FILE} & {path.name for path in (tmp_path / "artifact").iterdir()}


def test_a_new_training_without_resume_ignores_the_checkpoints_of_the_previous_one(
    make_model, script_f1, tmp_path
):
    checkpoints = tmp_path / "checkpoints"
    script_f1([0.9, 0.1, 0.1])
    train(make_model(), checkpoints)

    script_f1([0.1, 0.2, 0.3])
    fresh = train(make_model(), checkpoints)  # sans resume : on repart de zéro

    assert fresh.best_epoch == 3
    best = torch.load(checkpoints / BEST_FILE, map_location="cpu", weights_only=True)
    artifact = final_weights(fresh, tmp_path / "artifact")
    assert_same_weights({name: artifact[name] for name in best}, best)


def test_the_artifact_notes_the_revision_of_the_training_data(make_model, script_f1, tmp_path):
    script_f1([0.1, 0.2, 0.3])
    model = train(make_model())

    model.save(tmp_path / "artifact", data_revision="sha256:abc123")

    assert read_manifest(tmp_path / "artifact").data_revision == "sha256:abc123"
    assert load_artifact(tmp_path / "artifact").vocabulary == VOCABULARY
