"""Export de DistilBERT en artefact `bert-onnx` (ONNX int8), relu par le chargeur commun.

Le seam est `BertSuggester.save_onnx(dossier)`, puis `load_artifact(dossier)` : ce que le service
charge. Le DistilBERT est minuscule et construit localement (tests/tiny_bert.py).
"""

from __future__ import annotations

import hashlib
import tempfile

import numpy as np
import onnx
import onnxruntime
import pytest
import torch
from tiny_bert import save_tiny_distilbert
from tokenizers import Tokenizer

from tag_suggest.models import ArtifactError, load_artifact
from tag_suggest.models.artifact import read_manifest
from tag_suggest.models.bert import BertSuggester, Hyperparameters
from tag_suggest.models.onnx_export import OnnxExportError

VOCABULARY = ["python", "java", "c#", "évènement"]  # accent : l'empreinte est calculée en UTF-8
TITLES = [
    "python",
    "how to sort a list in python",
    "java stream",
    "c# async file",
    "how to java stream a list in a file how to java stream a list in a file",
    "",
    "async",
    "sort a python file",
    "java list",
    "c# list",
]


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> BertSuggester:
    pretrained = tmp_path_factory.mktemp("tiny") / "distilbert"
    save_tiny_distilbert(pretrained)
    model = BertSuggester(
        VOCABULARY,
        hyperparameters=Hyperparameters(
            pretrained=str(pretrained),
            max_epochs=2,
            batch_size=4,
            max_length=12,
            encoder_learning_rate=1e-3,
            head_learning_rate=1e-2,
            group_by_length=True,
        ),
    )
    titles = ["python list", "java stream", "c# file", "sort in python", "java file", "async c#"] * 4
    tags = [["python"], ["java"], ["c#"], ["python"], ["java"], ["c#", "évènement"]] * 4
    return model.fit(titles, tags, titles[:6], tags[:6])


@pytest.fixture(scope="module")
def artifact(trained, tmp_path_factory):
    directory = tmp_path_factory.mktemp("export") / "bert"
    trained.save_onnx(directory, data_revision="sha256:abc")
    return directory


def test_the_loaded_artifact_gives_nearly_the_scores_of_the_trained_model(trained, artifact):
    served = load_artifact(artifact)

    assert served.vocabulary == VOCABULARY
    expected = [dict(suggestion) for suggestion in trained.suggest(TITLES, k=4)]
    # Un titre à la fois et en paquets : axes dynamiques, et titre plus long que `max_length`.
    for suggested in (served.suggest(TITLES, k=4), [served.suggest([title], k=4)[0] for title in TITLES]):
        for title, scores, reference in zip(TITLES, suggested, expected):
            assert dict(scores) == pytest.approx(reference, abs=0.05), title


def test_the_artifact_holds_only_the_quantized_model_and_what_the_loader_needs(artifact):
    assert {path.name for path in artifact.iterdir()} == {
        "manifest.json",
        "model.onnx",
        "model.onnx.data",
        "tokenizer.json",
    }

    manifest = read_manifest(artifact)
    assert (manifest.type, manifest.data_revision) == ("bert-onnx", "sha256:abc")
    assert manifest.vocabulary == VOCABULARY
    assert {"onnxruntime", "tokenizers", "torch", "transformers", "onnx"} <= manifest.libraries.keys()
    tokenizer = Tokenizer.from_file(str(artifact / "tokenizer.json"))
    assert (tokenizer.padding, tokenizer.truncation) == (None, None)  # réglés par qui charge


def test_the_onnx_model_follows_the_contract_of_the_loader(artifact):
    session = onnxruntime.InferenceSession(artifact / "model.onnx", providers=["CPUExecutionProvider"])

    assert {i.name: i.type for i in session.get_inputs()} == {
        "input_ids": "tensor(int64)",
        "attention_mask": "tensor(int64)",
    }
    assert [(o.name, o.type) for o in session.get_outputs()] == [("logits", "tensor(float)")]
    metadata = session.get_modelmeta().custom_metadata_map
    assert metadata["max_length"] == "12"
    assert metadata["vocabulary_sha256"] == hashlib.sha256(
        '["python", "java", "c#", "évènement"]'.encode()
    ).hexdigest()
    for n, length in ((1, 1), (3, 12), (9, 5)):
        ones = np.ones((n, length), dtype=np.int64)
        assert session.run(None, {"input_ids": ones, "attention_mask": ones})[0].shape == (n, 4)


def test_the_weights_are_in_their_own_file_so_the_service_can_map_them(artifact):
    model = onnx.load(artifact / "model.onnx", load_external_data=False)

    inside = [t for t in model.graph.initializer if t.data_location != onnx.TensorProto.EXTERNAL]
    assert len(inside) < len(model.graph.initializer)
    assert max(onnx.numpy_helper.to_array(tensor).nbytes for tensor in inside) < 1024


def test_exporting_twice_to_the_same_directory_does_not_pile_up_the_weights(trained, tmp_path):
    trained.save_onnx(tmp_path / "bert")
    size = (tmp_path / "bert" / "model.onnx.data").stat().st_size

    trained.save_onnx(tmp_path / "bert")

    assert (tmp_path / "bert" / "model.onnx.data").stat().st_size == size


def test_an_artifact_without_its_weights_file_is_refused(trained, tmp_path):
    trained.save_onnx(tmp_path / "bert")
    (tmp_path / "bert" / "model.onnx.data").unlink()

    with pytest.raises(ArtifactError, match="model.onnx"):
        load_artifact(tmp_path / "bert")


def test_the_weights_are_quantized_per_channel_on_seven_bits(artifact):
    model = onnx.load(artifact / "model.onnx")

    assert "MatMulInteger" in {node.op_type for node in model.graph.node}
    tensors = {tensor.name: onnx.numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    classifier = next(t for t in tensors.values() if t.dtype == np.int8 and t.shape == (16, len(VOCABULARY)))
    assert np.abs(classifier).max() <= 64  # reduce_range
    # Un facteur d'échelle par tag, pas un seul pour toute la matrice : c'est ce qui garde les scores.
    assert any(t.dtype == np.float32 and t.shape == (len(VOCABULARY),) for t in tensors.values())


def test_exporting_does_not_change_the_trained_model(trained, tmp_path):
    before = {name: tensor.clone() for name, tensor in trained._model.state_dict().items()}
    device = trained._model.device
    trained._model.train()

    trained.save_onnx(tmp_path / "bert")

    assert trained._model.training  # copié, pas basculé
    assert trained._model.device == device
    after = trained._model.state_dict()
    assert all(torch.equal(before[name], after[name]) for name in before)


class Shifted(torch.nn.Module):
    """Un modèle dont l'export aurait décalé les logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids, attention_mask) + 0.01


@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (lambda model, options: (Shifted(model), options), "ne donne pas les logits de torch"),
        # Taille du paquet et longueur figées à celles de l'exemple de l'export.
        (lambda model, options: (model, options | {"dynamic_axes": {}}), "ne traite pas"),
    ],
    ids=["other-logits", "frozen-shapes"],
)
def test_an_onnx_model_that_differs_from_torch_is_refused_and_leaves_nothing_behind(
    trained, tmp_path, monkeypatch, spoil, message
):
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    real_export = torch.onnx.export

    def spoiled_export(model, args, path, **options):
        model, options = spoil(model, options)
        real_export(model, args, path, **options)

    monkeypatch.setattr(torch.onnx, "export", spoiled_export)

    with pytest.raises(OnnxExportError, match=message):
        trained.save_onnx(tmp_path / "bert")

    assert not (tmp_path / "bert").exists()
    assert list(temporary.iterdir()) == []


def test_an_untrained_model_cannot_be_exported(tmp_path):
    with pytest.raises(RuntimeError, match="entraîné"):
        BertSuggester(VOCABULARY).save_onnx(tmp_path / "bert")
    assert list(tmp_path.iterdir()) == []
