"""BERT servi en ONNX int8, sans torch ni transformers : seulement onnxruntime et tokenizers.

L'artefact (type `bert-onnx`) contient `model.onnx` (le graphe), `model.onnx.data` (les poids, dans leur
propre fichier : le système les projette en mémoire au lieu de les copier) et `tokenizer.json`. Le
modèle prend `input_ids` et `attention_mask` (int64, [n, l]) et rend `logits` (float32, [n, nombre de
tags]). Ses métadonnées notent la longueur maximale d'un titre en tokens (`max_length`) et l'empreinte du
vocabulaire (`vocabulary_sha256`) : un modèle associé au vocabulaire d'un autre est refusé au chargement.

Ici on ne fait que suggérer ; l'entraînement et l'export sont ailleurs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from tag_suggest.metrics import Suggestion
from tag_suggest.models.artifact import ArtifactError

ARTIFACT_TYPE = "bert-onnx"
MODEL_FILE = "model.onnx"
WEIGHTS_FILE = "model.onnx.data"  # nommé dans model.onnx, qui le cherche à côté de lui
TOKENIZER_FILE = "tokenizer.json"
LIBRARIES = ["onnxruntime", "tokenizers"]  # versions notées dans le manifeste

# Titres traités d'un coup, quel que soit l'appelant : la mémoire d'une inférence grandit avec le
# paquet, et des paquets de 32 dépassent les 512 Mio du service. Sur un fil, 4 va aussi vite que 8.
PREDICT_CHUNK = 4

onnxruntime.disable_telemetry_events()  # le service n'envoie rien à l'extérieur


def vocabulary_sha256(vocabulary: Sequence[str]) -> str:
    """Empreinte du vocabulaire, ordre compris, notée dans les métadonnées du modèle ONNX."""
    return hashlib.sha256(json.dumps(list(vocabulary), ensure_ascii=False).encode("utf-8")).hexdigest()


def _open_session(path: Path) -> onnxruntime.InferenceSession:
    """Ouvre le modèle avec les réglages les plus économes en mémoire (mesurés sous 512 Mio, 0,1 CPU)."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False  # sinon la mémoire du plus gros paquet n'est jamais rendue
    options.add_session_config_entry("session.disable_prepacking", "1")  # sinon les poids sont en double
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class OnnxBertSuggester:
    """Suggère les tags d'un titre, triés par la sigmoïde des logits du modèle ONNX."""

    def __init__(
        self, vocabulary: Sequence[str], session: onnxruntime.InferenceSession, tokenizer: Tokenizer
    ):
        self.vocabulary = list(vocabulary)
        self._session = session
        self._tokenizer = tokenizer

    def _logits(self, titles: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(titles)
        inputs = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
        }
        (logits,) = self._session.run(["logits"], inputs)
        return logits

    def suggest(self, titles: Sequence[str], k: int = 3) -> list[Suggestion]:
        """Renvoie, pour chaque titre, les k tags les plus probables avec leur score.

        La quantification dynamique calcule son échelle sur tout le paquet : le score d'un titre dépend
        donc légèrement des titres traités avec lui. C'est connu et sans conséquence sur le service.
        """
        titles = list(titles)
        suggestions: list[Suggestion] = []
        for start in range(0, len(titles), PREDICT_CHUNK):
            # En float64, exp ne déborde pas même pour un logit très négatif.
            logits = self._logits(titles[start : start + PREDICT_CHUNK]).astype(np.float64)
            scores = 1 / (1 + np.exp(-logits))
            top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            suggestions.extend(
                [(self.vocabulary[j], float(row[j])) for j in indices] for row, indices in zip(scores, top)
            )
        return suggestions

    @classmethod
    def load(cls, directory: str | Path, vocabulary: Sequence[str]) -> OnnxBertSuggester:
        """Ouvre `model.onnx` et `tokenizer.json`, et vérifie qu'ils vont avec `vocabulary`.

        Lève `ArtifactError` si un fichier manque ou est illisible, ou si le modèle a été exporté pour
        un autre vocabulaire.
        """
        model_path, tokenizer_path = Path(directory) / MODEL_FILE, Path(directory) / TOKENIZER_FILE
        for path in (model_path, tokenizer_path):
            if not path.is_file():
                raise ArtifactError(f"{path} est absent")
        # Les deux bibliothèques lèvent des exceptions de types variés, parfois `Exception` seule.
        try:
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as error:
            raise ArtifactError(f"{tokenizer_path} est illisible : {error}") from None
        try:
            session = _open_session(model_path)
        except Exception as error:
            raise ArtifactError(f"{model_path} est illisible : {error}") from None

        metadata = session.get_modelmeta().custom_metadata_map
        fingerprint = metadata.get("vocabulary_sha256")
        if fingerprint is None:
            raise ArtifactError(f"{model_path} : la métadonnée vocabulary_sha256 est absente")
        if fingerprint != vocabulary_sha256(vocabulary):
            raise ArtifactError(
                f"{model_path} : vocabulary_sha256 ne correspond pas au vocabulaire du manifeste : "
                "le modèle suggérerait de mauvais tags"
            )
        max_length = metadata.get("max_length", "")
        if not max_length.isdecimal() or int(max_length) < 1:
            raise ArtifactError(f"{model_path} : la métadonnée max_length est absente ou n'est pas un entier")

        # Réglé ici, pas repris du fichier : un tokenizer sauvé avec un padding fixe à 64 rendrait chaque
        # titre court aussi coûteux qu'un long.
        tokenizer.enable_truncation(max_length=int(max_length))
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]") or 0, pad_token="[PAD]", length=None)

        suggester = cls(vocabulary, session, tokenizer)
        # Un titre d'essai : la forme déclarée dans le fichier peut être dynamique, la vraie ne ment pas.
        try:
            shape = suggester._logits(["test"]).shape
        except Exception as error:
            raise ArtifactError(f"{model_path} ne traite pas un titre d'essai : {error}") from None
        if shape != (1, len(suggester.vocabulary)):
            raise ArtifactError(
                f"{model_path} : la sortie logits a la forme {shape} pour un titre, mais le vocabulaire "
                f"du manifeste a {len(suggester.vocabulary)} tags"
            )
        return suggester
