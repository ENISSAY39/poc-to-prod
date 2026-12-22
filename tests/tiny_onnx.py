"""Un artefact `bert-onnx` minuscule, construit sur place : aucun téléchargement, ni torch.

Le modèle additionne, pour chaque titre, les poids de ses mots (une ligne de `WORD_LOGITS` par mot) :
les logits attendus se calculent de tête. Les tokens de padding ont un poids énorme, donc oublier le
masque d'attention se voit tout de suite.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from tag_suggest.models.artifact import write_manifest

VOCABULARY = ["python", "java", "c#"]
# Empreinte calculée à part, avec sha256sum, sur le texte `["python", "java", "c#"]`.
VOCABULARY_SHA256 = "9d74cc76e4dcb867e5e47900044e4f980be28035c635b882a342f9b907053101"
MAX_LENGTH = 8  # en tokens, [CLS] et [SEP] compris

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
# Poids de chaque mot pour python, java et c# ; un mot inconnu ou un token spécial ne pèse rien.
WORD_LOGITS = {
    "snake": [2.0, 0.0, -1.0],
    "bean": [0.0, 3.0, 0.0],
    "sharp": [-1.0, 0.0, 1.5],
}
PADDING_LOGITS = [100.0, -100.0, 50.0]


def _tokenizer() -> Tokenizer:
    tokens = [*SPECIAL_TOKENS, *WORD_LOGITS]
    tokenizer = Tokenizer(models.WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    # Des réglages volontairement mauvais, comme peut en laisser l'entraînement : le chargeur doit les
    # remplacer.
    tokenizer.enable_truncation(max_length=3)
    tokenizer.enable_padding(length=64)
    return tokenizer


def _word_sum_graph() -> tuple[list, list]:
    """logits[n, tag] = somme, sur les tokens non masqués, du poids du token pour ce tag."""
    weights = np.zeros((len(SPECIAL_TOKENS) + len(WORD_LOGITS), 3), dtype=np.float32)
    weights[0] = PADDING_LOGITS
    weights[len(SPECIAL_TOKENS) :] = list(WORD_LOGITS.values())
    nodes = [
        helper.make_node("Gather", ["weights", "input_ids"], ["by_token"]),
        helper.make_node("Cast", ["attention_mask"], ["mask"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["mask", "last"], ["mask_3d"]),
        helper.make_node("Mul", ["by_token", "mask_3d"], ["masked"]),
        helper.make_node("ReduceSum", ["masked", "tokens"], ["logits"], keepdims=0),
    ]
    constants = [
        numpy_helper.from_array(weights, "weights"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "last"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "tokens"),
    ]
    return nodes, constants


def _shape_probe_graph() -> tuple[list, list]:
    """logits[n, :] = [nombre de titres / 10, longueur en tokens / 10, 0] : montre la forme du paquet reçu."""
    nodes = [
        helper.make_node("Shape", ["input_ids"], ["shape"]),
        helper.make_node("Cast", ["shape"], ["shape_float"], to=TensorProto.FLOAT),
        helper.make_node("Div", ["shape_float", "ten"], ["scaled"]),
        helper.make_node("Concat", ["scaled", "zero"], ["row"], axis=0),
        helper.make_node("Gather", ["shape", "first"], ["titles"]),
        helper.make_node("Concat", ["titles", "three"], ["target"], axis=0),
        helper.make_node("Expand", ["row", "target"], ["logits"]),
        # Le masque ne sert pas ici, mais il reste une entrée du modèle.
        helper.make_node("Identity", ["attention_mask"], ["unused"]),
    ]
    constants = [
        numpy_helper.from_array(np.array([10], dtype=np.float32), "ten"),
        numpy_helper.from_array(np.array([0], dtype=np.float32), "zero"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "first"),
        numpy_helper.from_array(np.array([3], dtype=np.int64), "three"),
    ]
    return nodes, constants


def save_tiny_onnx(directory: Path, *, metadata: dict | None = None, shape_probe: bool = False) -> Path:
    """Écrit dans `directory` un artefact `bert-onnx` complet, au vocabulaire `VOCABULARY`.

    `metadata` remplace les métadonnées du modèle (défaut : les bonnes). `shape_probe` choisit le modèle
    dont les scores révèlent la forme des paquets qu'il reçoit (voir `seen_shape`).
    """
    directory.mkdir(parents=True, exist_ok=True)
    nodes, constants = _shape_probe_graph() if shape_probe else _word_sum_graph()
    graph = helper.make_graph(
        nodes,
        "tiny",
        [
            helper.make_tensor_value_info(name, TensorProto.INT64, ["n", "l"])
            for name in ("input_ids", "attention_mask")
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", "tags"])],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    if metadata is None:
        metadata = {"vocabulary_sha256": VOCABULARY_SHA256, "max_length": str(MAX_LENGTH)}
    helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    onnx.save(model, str(directory / "model.onnx"))
    _tokenizer().save(str(directory / "tokenizer.json"))
    write_manifest(directory, "bert-onnx", VOCABULARY, ["onnxruntime", "tokenizers"])
    return directory


def seen_shape(suggestion: list[tuple[str, float]]) -> tuple[int, int]:
    """(titres, tokens) du paquet où un titre a été traité, d'après une suggestion de `shape_probe`."""
    scores = dict(suggestion)
    titles, tokens = (10 * np.log(scores[tag] / (1 - scores[tag])) for tag in ("python", "java"))
    return round(float(titles)), round(float(tokens))
