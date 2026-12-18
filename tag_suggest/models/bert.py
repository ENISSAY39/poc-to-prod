"""Modèle BERT : fine-tuning complet de bert-base-uncased avec une tête multi-label
(sigmoïde + BCE). Voir docs/adr/0002-modele-bert-fine-tune.md.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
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
from tag_suggest.models.artifact import write_manifest
from tag_suggest.models.checkpoints import (
    CheckpointStore,
    capture_random_states,
    restore_random_states,
)

PRETRAINED = "bert-base-uncased"
MAX_LENGTH = 64
ENCODER_LEARNING_RATE = 2e-5
HEAD_LEARNING_RATE = 1e-3  # la tête part de zéro : à 2e-5 elle reste sous-entraînée (ADR-0002)
BATCH_SIZE = 32
MAX_EPOCHS = 20
WARMUP_RATIO = 0.1
LIBRARIES = ["transformers", "torch"]  # versions notées dans le manifeste


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class Hyperparameters:
    """Réglages de l'entraînement (ADR-0002). `pretrained` peut être un dossier local (tests)."""

    pretrained: str = PRETRAINED
    max_length: int = MAX_LENGTH
    encoder_learning_rate: float = ENCODER_LEARNING_RATE
    head_learning_rate: float = HEAD_LEARNING_RATE
    batch_size: int = BATCH_SIZE
    max_epochs: int = MAX_EPOCHS
    warmup_ratio: float = WARMUP_RATIO


class BertSuggester:
    """Suggère les tags d'un titre, triés par la sigmoïde de la tête de classification."""

    def __init__(
        self,
        vocabulary: Sequence[str],
        seed: int = 42,
        hyperparameters: Hyperparameters | None = None,
    ):
        self.vocabulary = list(vocabulary)
        self.seed = seed
        self.hyperparameters = hyperparameters or Hyperparameters()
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
            max_length=self.hyperparameters.max_length,
            return_tensors="pt",
        )

    def _targets(self, tags: Sequence[Sequence[str]]) -> torch.Tensor:
        index = {tag: i for i, tag in enumerate(self.vocabulary)}
        targets = torch.zeros(len(tags), len(self.vocabulary))
        for row, post_tags in enumerate(tags):
            for tag in post_tags:
                targets[row, index[tag]] = 1.0
        return targets

    def _training_config(self, data: Sequence, k: int) -> dict:
        """Ce qui doit être identique pour qu'une reprise donne le même entraînement."""
        fingerprint = hashlib.sha256(json.dumps(data, ensure_ascii=False).encode("utf-8")).hexdigest()
        return {
            **asdict(self.hyperparameters),
            "seed": self.seed,
            "k": k,
            "vocabulary": self.vocabulary,
            "data": fingerprint,
        }

    def fit(
        self,
        train_titles: Sequence[str],
        train_tags: Sequence[Sequence[str]],
        val_titles: Sequence[str],
        val_tags: Sequence[Sequence[str]],
        k: int = 3,
        *,
        checkpoint_dir: str | Path | None = None,
        resume: bool = False,
    ) -> BertSuggester:
        """Fine-tune BERT et garde l'epoch au meilleur F1 micro de validation.

        Avec `checkpoint_dir`, écrit à chaque epoch un checkpoint « dernier » (de quoi reprendre à
        l'identique) et, quand le F1 progresse, un checkpoint « meilleur » ; le modèle final vient
        du meilleur (ADR-0008). Avec `resume`, repart du dernier checkpoint s'il existe, et lève
        `CheckpointError` si la configuration a changé.
        """
        if resume and checkpoint_dir is None:
            raise ValueError("resume demande un dossier de checkpoints")
        hp = self.hyperparameters
        store = CheckpointStore(checkpoint_dir) if checkpoint_dir is not None else None
        data = [
            list(train_titles),
            [list(t) for t in train_tags],
            list(val_titles),
            [list(t) for t in val_tags],
        ]
        config = self._training_config(data, k)
        saved = None
        if store is not None:
            if resume and store.has_last():
                saved = store.load_last(config)  # refuse avant de charger quoi que ce soit d'autre
            else:
                if resume:
                    print(f"  aucun checkpoint dans {store.directory} : entraînement depuis le début")
                store.clear()

        torch.manual_seed(self.seed)
        self._tokenizer = AutoTokenizer.from_pretrained(hp.pretrained)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            hp.pretrained,
            num_labels=len(self.vocabulary),
            problem_type="multi_label_classification",  # sigmoïde + BCEWithLogitsLoss
            id2label=dict(enumerate(self.vocabulary)),
            label2id={tag: i for i, tag in enumerate(self.vocabulary)},
        ).to(self.device)

        encoded = self._encode(train_titles)
        loader_generator = torch.Generator().manual_seed(self.seed)
        batches = DataLoader(
            TensorDataset(encoded["input_ids"], encoded["attention_mask"], self._targets(train_tags)),
            batch_size=hp.batch_size,
            shuffle=True,
            generator=loader_generator,
        )
        head = list(self._model.classifier.parameters())
        head_ids = {id(p) for p in head}
        encoder = [p for p in self._model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": encoder, "lr": hp.encoder_learning_rate},
                {"params": head, "lr": hp.head_learning_rate},
            ]
        )
        total_steps = len(batches) * hp.max_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(hp.warmup_ratio * total_steps), total_steps
        )

        best_score, best_state, first_epoch = -1.0, None, 1
        if saved is not None:
            self._model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            self.val_f1_micro_by_epoch = dict(saved["val_f1_micro_by_epoch"])
            best_score, self.best_epoch = saved["best_score"], saved["best_epoch"]
            first_epoch = saved["epoch"] + 1
            restore_random_states(saved["random_states"], loader_generator)
            print(f"  reprise après l'epoch {saved['epoch']} ({store.last_path})")

        for epoch in range(first_epoch, hp.max_epochs + 1):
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
                weights = {n: t.detach().cpu().clone() for n, t in self._model.state_dict().items()}
                if store is not None:
                    store.save_best(weights)
                else:
                    best_state = weights
            if store is not None:
                store.save_last(
                    {
                        "config": config,
                        "epoch": epoch,
                        "model": self._model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "random_states": capture_random_states(loader_generator),
                        "val_f1_micro_by_epoch": self.val_f1_micro_by_epoch,
                        "best_score": best_score,
                        "best_epoch": self.best_epoch,
                    }
                )

        self._model.load_state_dict(store.load_best() if store is not None else best_state)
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

    def save(self, directory: str | Path, data_revision: str | None = None) -> None:
        """Sauve modèle et tokenizer avec save_pretrained (safetensors), et le manifeste (ADR-0007).

        `data_revision` : révision du dataset d'entraînement, notée dans le manifeste (ADR-0016).
        """
        self._model.save_pretrained(directory)
        self._tokenizer.save_pretrained(directory)
        write_manifest(directory, "bert", self.vocabulary, LIBRARIES, data_revision=data_revision)

    @classmethod
    def load(cls, directory: str | Path, vocabulary: Sequence[str]) -> BertSuggester:
        """Recharge ce que `save` a écrit ; le chargeur a déjà vérifié id2label contre le vocabulaire."""
        suggester = cls(vocabulary)
        suggester._tokenizer = AutoTokenizer.from_pretrained(directory)
        suggester._model = AutoModelForSequenceClassification.from_pretrained(directory).to(suggester.device)
        return suggester
