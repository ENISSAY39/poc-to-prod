"""Réglage « réentraînement » de BERT : DistilBERT, vocabulaire complet, titres groupés par longueur.

Le seam est `BertSuggester.for_retraining(...).fit(...)`, comme pour les checkpoints. Le DistilBERT est
minuscule et construit localement (tests/tiny_bert.py) : ni téléchargement, ni vrai entraînement.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from tiny_bert import save_tiny_distilbert

from tag_suggest.models import bert as bert_module
from tag_suggest.models.bert import (
    RETRAINING_HYPERPARAMETERS,
    BertSuggester,
    Hyperparameters,
    length_grouped_batches,
)
from tag_suggest.models.checkpoints import CheckpointError

VOCABULARY = ["python", "java", "c#", "async"]
WORDS = ["python", "java", "sort", "list", "file", "stream"]
# 40 titres de 1 à 10 mots ; python : 20 titres sur 40, java : 10, c# : 10, async : aucun.
TRAIN_TITLES = [" ".join(WORDS[(i + j) % 6] for j in range(i % 10 + 1)) for i in range(40)]
TRAIN_TAGS = [[["python"], ["java"], ["python"], ["c#"]][i % 4] for i in range(40)]
VAL_TITLES = ["python sort", "java list", "c# file"]
VAL_TAGS = [["python"], ["java"], ["c#"]]


@pytest.fixture(scope="module")
def pretrained(tmp_path_factory) -> str:
    directory = tmp_path_factory.mktemp("tiny") / "distilbert"
    save_tiny_distilbert(directory)
    return str(directory)


@pytest.fixture
def make_model(pretrained, monkeypatch):
    def make(**overrides) -> BertSuggester:
        tiny = {"pretrained": pretrained, "max_epochs": 3, "batch_size": 4, "max_length": 16}
        monkeypatch.setattr(
            bert_module,
            "RETRAINING_HYPERPARAMETERS",
            replace(RETRAINING_HYPERPARAMETERS, **(tiny | overrides)),
        )
        return BertSuggester.for_retraining(VOCABULARY)

    return make


def train(model: BertSuggester, **options) -> BertSuggester:
    return model.fit(TRAIN_TITLES, TRAIN_TAGS, VAL_TITLES, VAL_TAGS, **options)


def weights(model: BertSuggester, directory: Path) -> dict[str, torch.Tensor]:
    model.save(directory)
    return load_file(directory / "model.safetensors")


def test_the_retraining_settings_are_the_measured_ones_and_those_of_the_lab_do_not_change():
    settings = BertSuggester.for_retraining(VOCABULARY).hyperparameters

    assert settings == Hyperparameters(
        pretrained="distilbert-base-uncased",
        max_length=64,
        encoder_learning_rate=5e-5,
        head_learning_rate=1e-3,
        batch_size=32,
        max_epochs=6,
        warmup_ratio=0.1,
        group_by_length=True,
        init_head_from_frequencies=True,
    )
    # ADR-0002
    assert BertSuggester(VOCABULARY).hyperparameters == Hyperparameters(
        pretrained="bert-base-uncased",
        max_length=64,
        encoder_learning_rate=2e-5,
        head_learning_rate=1e-3,
        batch_size=32,
        max_epochs=20,
        warmup_ratio=0.1,
        group_by_length=False,
        init_head_from_frequencies=False,
    )


# --- tête de classification ---


def test_the_head_starts_from_the_frequency_of_each_tag(make_model, tmp_path):
    # Pas d'apprentissage : les poids après `fit` sont ceux du départ.
    model = train(make_model(encoder_learning_rate=0.0, head_learning_rate=0.0, max_epochs=1))

    start = weights(model, tmp_path / "a")
    bias = start["classifier.bias"].tolist()
    assert bias[0] == pytest.approx(0.0)  # la moitié des titres
    assert bias[1] == bias[2] == pytest.approx(math.log(1 / 3))  # un quart des titres
    assert -20 < bias[3] < -10  # jamais vu : borné, pas -inf
    # Poids divisés par dix : au départ, le score d'un tag est presque sa fréquence.
    assert start["classifier.weight"].std() < 0.004  # 0,02 à l'initialisation de transformers
    assert start["pre_classifier.weight"].std() > 0.01
    scores = dict(model.suggest(["python sort"], k=4)[0])
    assert scores["python"] == pytest.approx(0.5, abs=0.02)
    assert scores["java"] == pytest.approx(0.25, abs=0.02)


def test_both_new_layers_of_the_head_learn_at_the_rate_of_the_head(make_model, pretrained, tmp_path):
    frozen = weights(
        train(make_model(encoder_learning_rate=0.0, head_learning_rate=0.0, max_epochs=1)), tmp_path / "a"
    )
    trained = weights(train(make_model(encoder_learning_rate=0.0, max_epochs=1)), tmp_path / "b")

    changed = {name for name in frozen if not torch.equal(frozen[name], trained[name])}
    assert changed == {
        "pre_classifier.weight",
        "pre_classifier.bias",
        "classifier.weight",
        "classifier.bias",
    }


# --- paquets de titres de longueur proche ---


def test_length_grouped_batches_use_each_title_once_and_little_padding():
    lengths = [5 + (i * 7919) % 40 for i in range(1003)]
    batches = length_grouped_batches(lengths, 32, torch.Generator().manual_seed(0))

    assert len(batches) == 32  # 1003 / 32, arrondi au-dessus
    assert max(map(len, batches)) == 32
    assert sorted(i for batch in batches for i in batch) == list(range(1003))
    padded = sum(len(batch) * max(lengths[i] for i in batch) for batch in batches)
    assert padded < 1.1 * sum(lengths)  # au hasard, ce serait environ 1,7 fois
    longest = [max(lengths[i] for i in batch) for batch in batches]
    assert longest not in (sorted(longest), sorted(longest, reverse=True))  # paquets mélangés


def test_length_grouped_batches_change_at_each_epoch_and_follow_the_seed():
    lengths = [3 + i % 20 for i in range(500)]

    def epochs(seed: int) -> list[list[list[int]]]:
        generator = torch.Generator().manual_seed(seed)
        return [length_grouped_batches(lengths, 8, generator) for _ in range(2)]

    first, second = epochs(1)
    assert {frozenset(b) for b in first} != {frozenset(b) for b in second}  # pas seulement l'ordre
    assert epochs(1) == [first, second]
    assert epochs(2)[0] != first


def test_training_pads_each_batch_to_its_own_longest_title(make_model, monkeypatch):
    from transformers import DistilBertForSequenceClassification

    seen: list[torch.Tensor] = []
    forward = DistilBertForSequenceClassification.forward

    def recording(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if labels is not None:  # entraînement, pas validation
            seen.append(attention_mask.cpu())
        return forward(self, input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs)

    monkeypatch.setattr(DistilBertForSequenceClassification, "forward", recording)
    train(make_model(max_epochs=1))

    assert sum(len(mask) for mask in seen) == len(TRAIN_TITLES)
    assert all(int(mask.sum(dim=1).max()) == mask.shape[1] for mask in seen)  # aucune colonne de trop
    assert len({mask.shape[1] for mask in seen}) > 1


# --- checkpoints ---


class Crash(Exception):
    """Plantage simulé."""


@pytest.mark.parametrize("interrupted_epoch", [1, 2])
def test_a_resumed_retraining_gives_the_same_weights_as_an_uninterrupted_one(
    make_model, monkeypatch, tmp_path, interrupted_epoch
):
    straight = train(make_model())

    real_f1, calls = bert_module.metrics.f1_micro, iter(range(1, 100))

    def crashing_f1(*args):
        if next(calls) == interrupted_epoch + 1:
            raise Crash
        return real_f1(*args)

    with monkeypatch.context() as patch, pytest.raises(Crash):
        patch.setattr(bert_module.metrics, "f1_micro", crashing_f1)
        train(make_model(), checkpoint_dir=tmp_path / "checkpoints")
    resumed = train(make_model(), checkpoint_dir=tmp_path / "checkpoints", resume=True)

    a, b = weights(resumed, tmp_path / "a"), weights(straight, tmp_path / "b")
    assert a.keys() == b.keys()
    assert [name for name in a if not torch.equal(a[name], b[name])] == []
    assert resumed.summary() == straight.summary()


@pytest.mark.parametrize("setting", ["group_by_length", "init_head_from_frequencies"])
def test_a_retraining_does_not_resume_from_a_checkpoint_of_another_setting(make_model, tmp_path, setting):
    train(make_model(max_epochs=1, **{setting: False}), checkpoint_dir=tmp_path)

    with pytest.raises(CheckpointError, match=setting):
        train(make_model(max_epochs=1), checkpoint_dir=tmp_path, resume=True)


def test_a_checkpoint_written_before_these_settings_existed_can_still_be_resumed(make_model, tmp_path):
    lab = {"group_by_length": False, "init_head_from_frequencies": False}
    train(make_model(**lab), checkpoint_dir=tmp_path)

    config = torch.load(tmp_path / "last.pt", weights_only=False)["config"]

    assert not lab.keys() & config.keys()  # même configuration qu'avant : la reprise n'est pas refusée
    train(make_model(**lab), checkpoint_dir=tmp_path, resume=True)
