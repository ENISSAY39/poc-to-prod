"""Modèle BERT : fine-tuning complet de bert-base-uncased avec une tête multi-label
(sigmoïde + BCE). Voir docs/adr/0002-modele-bert-fine-tune.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from tag_suggest import metrics
from tag_suggest.metrics import Suggestion

PRETRAINED = "bert-base-uncased"
MAX_LENGTH = 64
ENCODER_LEARNING_RATE = 2e-5
HEAD_LEARNING_RATE = 1e-3  # la tête part de zéro : à 2e-5 elle reste sous-entraînée (ADR-0002)
BATCH_SIZE = 32
MAX_EPOCHS = 20
WARMUP_RATIO = 0.1


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BertSuggester:
    """Suggère les tags d'un titre, triés par la sigmoïde de la tête de classification."""

    def __init__(self, vocabulary: Sequence[str], seed: int = 42):
        self.vocabulary = list(vocabulary)
        self.seed = seed
        self.best_epoch: int | None = None
        self.val_f1_micro_by_epoch: dict[int, float] = {}
        self.device = _device()
        self._tokenizer = None
        self._model = None

    def _encode(self, titles: Sequence[str]) -> dict[str, torch.Tensor]:
        return self._tokenizer(
            list(titles),
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

    def _targets(self, tags: Sequence[Sequence[str]]) -> torch.Tensor:
        index = {tag: i for i, tag in enumerate(self.vocabulary)}
        targets = torch.zeros(len(tags), len(self.vocabulary))
        for row, post_tags in enumerate(tags):
            for tag in post_tags:
                targets[row, index[tag]] = 1.0
        return targets

    def fit(
        self,
        train_titles: Sequence[str],
        train_tags: Sequence[Sequence[str]],
        val_titles: Sequence[str],
        val_tags: Sequence[Sequence[str]],
        k: int = 3,
    ) -> BertSuggester:
        """Fine-tune BERT et garde l'epoch au meilleur F1 micro de validation."""
        torch.manual_seed(self.seed)
        self._tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            PRETRAINED,
            num_labels=len(self.vocabulary),
            problem_type="multi_label_classification",  # sigmoïde + BCEWithLogitsLoss
            id2label=dict(enumerate(self.vocabulary)),
            label2id={tag: i for i, tag in enumerate(self.vocabulary)},
        ).to(self.device)

        encoded = self._encode(train_titles)
        batches = DataLoader(
            TensorDataset(
                encoded["input_ids"], encoded["attention_mask"], self._targets(train_tags)
            ),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        head = list(self._model.classifier.parameters())
        head_ids = {id(p) for p in head}
        encoder = [p for p in self._model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [{"params": encoder, "lr": ENCODER_LEARNING_RATE}, {"params": head, "lr": HEAD_LEARNING_RATE}]
        )
        total_steps = len(batches) * MAX_EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(WARMUP_RATIO * total_steps), total_steps
        )

        best_score, best_state = -1.0, None
        for epoch in range(1, MAX_EPOCHS + 1):
            self._model.train()
            total_loss = 0.0
            for input_ids, attention_mask, targets in batches:
                loss = self._model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attention_mask.to(self.device),
                    labels=targets.to(self.device),
                ).loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total_loss += loss.item()

            score = metrics.f1_micro(val_tags, metrics.tags_only(self.suggest(val_titles, k)), k)
            self.val_f1_micro_by_epoch[epoch] = score
            print(f"  epoch {epoch}: loss {total_loss / len(batches):.4f}, val f1_micro {score:.4f}")
            if score > best_score:
                best_score, self.best_epoch = score, epoch
                best_state = {n: t.detach().cpu().clone() for n, t in self._model.state_dict().items()}

        self._model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def suggest(self, titles: Sequence[str], k: int = 3) -> list[Suggestion]:
        """Renvoie, pour chaque titre, les k tags les plus probables avec leur score."""
        if self._model is None:
            raise RuntimeError("le modèle n'est pas entraîné")
        self._model.eval()
        titles = list(titles)
        suggestions: list[Suggestion] = []
        for start in range(0, len(titles), BATCH_SIZE):
            encoded = self._encode(titles[start : start + BATCH_SIZE]).to(self.device)
            scores = torch.sigmoid(self._model(**encoded).logits)
            top = scores.topk(k, dim=1)
            for values, indices in zip(top.values.tolist(), top.indices.tolist()):
                suggestions.append([(self.vocabulary[j], v) for j, v in zip(indices, values)])
        return suggestions

    def summary(self) -> dict:
        """Epoch retenue, pour metrics.json."""
        return {
            "device": str(self.device),
            "best_epoch": self.best_epoch,
            "val_f1_micro_by_epoch": {str(e): s for e, s in self.val_f1_micro_by_epoch.items()},
        }

    def save(self, directory: str | Path) -> None:
        """Sauvegarde modèle et tokenizer avec save_pretrained ; le vocabulaire est dans config.json."""
        self._model.save_pretrained(directory)
        self._tokenizer.save_pretrained(directory)

    @classmethod
    def load(cls, directory: str | Path) -> BertSuggester:
        model = AutoModelForSequenceClassification.from_pretrained(directory)
        id2label = model.config.id2label
        suggester = cls([id2label[i] for i in range(len(id2label))])
        suggester._tokenizer = AutoTokenizer.from_pretrained(directory)
        suggester._model = model.to(suggester.device)
        return suggester
