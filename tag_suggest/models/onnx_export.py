"""Export d'un DistilBERT entraîné en artefact `bert-onnx` : ONNX, puis quantification int8.

L'artefact est lu par `onnx_bert.py`, sans torch. Le modèle fp32 intermédiaire (quatre fois plus gros)
reste dans un dossier temporaire, le temps de vérifier qu'il donne les mêmes logits que torch.

La quantification est faite par canal et sur 7 bits (`per_channel`, `reduce_range`) : avec les réglages
par défaut d'onnxruntime, le F1 micro du test historique perd plus d'un point (mesures du ticket #31).
"""

from __future__ import annotations

import copy
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

from tag_suggest.models.artifact import ArtifactError, write_manifest
from tag_suggest.models.onnx_bert import (
    ARTIFACT_TYPE,
    LIBRARIES,
    MODEL_FILE,
    TOKENIZER_FILE,
    WEIGHTS_FILE,
    vocabulary_sha256,
)

OPSET = 17
LOGIT_TOLERANCE = 1e-3  # écart absolu accepté entre torch et l'ONNX fp32
EXTERNAL_WEIGHTS_BYTES = 1024  # en dessous, un tenseur reste dans le graphe
EXAMPLE_SHAPE = (2, 7)  # titres × tokens de l'exemple tracé à l'export


class OnnxExportError(ArtifactError):
    """Le modèle ONNX ne reproduit pas le modèle torch."""


class _Logits(torch.nn.Module):
    """Le modèle réduit au contrat ONNX : `input_ids` et `attention_mask` donnent `logits`."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def _example(shape: tuple[int, int], tokens: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """Un paquet de titres tirés au hasard ; chacun est plus court que le précédent (rembourrage)."""
    n, length = shape
    input_ids = torch.randint(tokens, shape, generator=generator)
    real_lengths = torch.tensor([max(1, length - row) for row in range(n)])
    attention_mask = (torch.arange(length) < real_lengths[:, None]).long()
    return input_ids, attention_mask


def _check_same_logits(model: _Logits, path: Path, tokens: int, max_length: int) -> None:
    """Compare torch et ONNX sur d'autres formes que celle de l'export, qui a pu figer une dimension."""
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    generator = torch.Generator().manual_seed(0)
    for shape in ((1, 3), (1, max_length), (5, max(2, max_length // 2)), (8, max_length)):
        input_ids, attention_mask = _example(shape, tokens, generator)
        expected = model(input_ids, attention_mask).numpy()
        try:
            (logits,) = session.run(
                ["logits"], {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()}
            )
        except Exception as error:  # onnxruntime lève des exceptions de types variés
            raise OnnxExportError(
                f"Le modèle ONNX ne traite pas {shape[0]} titre(s) de {shape[1]} tokens : {error}"
            ) from error
        if logits.shape != expected.shape or not np.allclose(logits, expected, rtol=0, atol=LOGIT_TOLERANCE):
            gap = np.abs(logits - expected).max() if logits.shape == expected.shape else "forme différente"
            raise OnnxExportError(
                f"Le modèle ONNX ne donne pas les logits de torch pour {shape[0]} titre(s) de {shape[1]} "
                f"tokens (écart maximal : {gap}, toléré : {LOGIT_TOLERANCE})"
            )


@torch.no_grad()
def export_onnx(
    model: torch.nn.Module,
    tokenizer,
    vocabulary: Sequence[str],
    max_length: int,
    directory: str | Path,
    data_revision: str | None = None,
) -> None:
    """Écrit dans `directory` l'artefact `bert-onnx` de `model` (classification de transformers).

    `model` n'est ni déplacé ni modifié : l'export travaille sur une copie, sur CPU et en mode éval.
    Lève `OnnxExportError`, avant d'écrire dans `directory`, si l'ONNX fp32 s'écarte de torch.
    """
    exported = _Logits(copy.deepcopy(model).to("cpu").eval()).eval()
    tokens = model.config.vocab_size
    directory = Path(directory)

    with tempfile.TemporaryDirectory(prefix="tag-suggest-onnx-") as temporary:
        fp32, int8 = Path(temporary) / "fp32.onnx", Path(temporary) / "int8.onnx"
        with warnings.catch_warnings():
            # Exportateur « legacy » choisi exprès, et constantes figées par le tracé : vérifiées juste après.
            warnings.simplefilter("ignore")
            torch.onnx.export(
                exported,
                _example(EXAMPLE_SHAPE, tokens, torch.Generator().manual_seed(1)),
                str(fp32),
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "n", 1: "l"},
                    "attention_mask": {0: "n", 1: "l"},
                    "logits": {0: "n"},
                },
                opset_version=OPSET,
                dynamo=False,
            )
        _check_same_logits(exported, fp32, tokens, max_length)
        quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)

        quantized = onnx.load(int8)
        onnx.helper.set_model_props(
            quantized, {"vocabulary_sha256": vocabulary_sha256(vocabulary), "max_length": str(max_length)}
        )
        directory.mkdir(parents=True, exist_ok=True)
        (directory / WEIGHTS_FILE).unlink(missing_ok=True)  # `onnx` écrirait à la suite de l'ancien
        # Poids à part : le service les projette en mémoire, soit 70 Mio de moins (mesuré, ticket #31).
        onnx.save(
            quantized,
            directory / MODEL_FILE,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=WEIGHTS_FILE,
            size_threshold=EXTERNAL_WEIGHTS_BYTES,
        )

    # Sans la troncature ni le rembourrage du dernier appel : c'est le chargeur qui les règle.
    fast = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    fast.no_truncation()
    fast.no_padding()
    fast.save(str(directory / TOKENIZER_FILE))
    write_manifest(
        directory,
        ARTIFACT_TYPE,
        list(vocabulary),
        [*LIBRARIES, "onnx", "torch", "transformers"],
        data_revision=data_revision,
    )
