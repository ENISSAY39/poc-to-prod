"""Un BERT et un DistilBERT minuscules, initialisés au hasard, avec un tokenizer construit localement.

Aucun téléchargement, aucun GPU : partagés par les tests du chargeur, des checkpoints et de l'export.
"""

from __future__ import annotations

from pathlib import Path

WORDS = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "python", "java", "list", "how", "to",
    "c", "#", "sort", "in", "a", "file", "stream", "async",
]  # fmt: skip


def save_tiny_bert(directory: Path, vocabulary: list[str]) -> None:
    """Écrit dans `directory` un modèle de classification minuscule et son tokenizer (save_pretrained)."""
    from transformers import BertConfig, BertForSequenceClassification

    config = BertConfig(
        vocab_size=len(WORDS),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        id2label=dict(enumerate(vocabulary)),
        label2id={tag: i for i, tag in enumerate(vocabulary)},
        problem_type="multi_label_classification",
    )
    BertForSequenceClassification(config).save_pretrained(directory)
    _save_tokenizer(directory)


def save_tiny_distilbert(directory: Path) -> None:
    """Écrit dans `directory` un DistilBERT minuscule pré-entraîné « comme le vrai » : modèle de langue
    masqué, donc sans tête de classification, qui est neuve à chaque entraînement.
    """
    from transformers import DistilBertConfig, DistilBertForMaskedLM

    config = DistilBertConfig(vocab_size=len(WORDS), dim=16, n_layers=2, n_heads=2, hidden_dim=32)
    DistilBertForMaskedLM(config).save_pretrained(directory)
    _save_tokenizer(directory)


def _save_tokenizer(directory: Path) -> None:
    from transformers import BertTokenizer  # le tokenizer de distilbert-base-uncased est celui de BERT

    vocab_file = directory.parent / f"{directory.name}-vocab.txt"
    vocab_file.write_text("\n".join(WORDS), encoding="utf-8")
    BertTokenizer(str(vocab_file)).save_pretrained(directory)
