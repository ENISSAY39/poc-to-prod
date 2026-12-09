"""Un BERT minuscule, initialisé au hasard, avec un tokenizer construit localement.

Aucun téléchargement, aucun GPU : partagé par les tests du chargeur et des checkpoints.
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
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    directory.mkdir(parents=True, exist_ok=True)
    vocab_file = directory.parent / f"{directory.name}-vocab.txt"
    vocab_file.write_text("\n".join(WORDS), encoding="utf-8")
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
    BertTokenizer(str(vocab_file)).save_pretrained(directory)
