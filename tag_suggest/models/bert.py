"""Modèle BERT : fine-tuning complet d'un encodeur pré-entraîné avec une tête multi-label
(sigmoïde + BCE). Voir docs/adr/0002-modele-bert-fine-tune.md.

Deux réglages, un même code. Celui du lab 1 (ADR-0002) : `bert-base-uncased`, 50 tags, servi par torch.
Celui du réentraînement (`for_retraining`, ticket #31) : `distilbert-base-uncased`, plus d'un millier de
tags, entraîné sur CPU en quelques heures puis exporté en ONNX int8 (`save_onnx`) pour être servi sans torch.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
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
    # Paquets de titres de longueur proche, chacun complété à son plus long titre (et non au plus long de
    # tous) : c'est l'essentiel du temps d'entraînement sur CPU.
    group_by_length: bool = False
    # Départ de la tête : le biais de chaque tag donne sa fréquence, et les poids sont réduits. Avec
    # beaucoup de tags rares, les premières étapes ne servent plus à apprendre que presque tout est absent.
    init_head_from_frequencies: bool = False


RETRAINING_HYPERPARAMETERS = Hyperparameters(
    pretrained="distilbert-base-uncased",
    encoder_learning_rate=5e-5,
    max_epochs=6,
    group_by_length=True,
    init_head_from_frequencies=True,
)
# Réglages arrivés après les premiers checkpoints : absents de la configuration quand ils ne servent pas,
# pour qu'un checkpoint plus ancien puisse encore être repris.
LATER_SETTINGS = ("group_by_length", "init_head_from_frequencies")

LENGTH_BLOCK = 50  # paquets par bloc de titres triés par longueur
MIN_FREQUENCY = 1e-6  # borne la fréquence d'un tag, dont le logit serait infini à 0 ou à 1
HEAD_WEIGHT_SCALE = 0.1


def length_grouped_batches(
    lengths: Sequence[int], batch_size: int, generator: torch.Generator
) -> list[list[int]]:
    """Les paquets d'une epoch : des listes d'indices de titres de longueur proche.

    Les titres sont mélangés, puis triés par longueur à l'intérieur de gros blocs, et les paquets
    obtenus sont mélangés à leur tour. Tout l'aléa vient de `generator` : son état suffit pour
    reprendre un entraînement à l'identique (ADR-0008).
    """
    order = torch.randperm(len(lengths), generator=generator).tolist()
    block = batch_size * LENGTH_BLOCK
    batches = []
    for start in range(0, len(order), block):
        rows = sorted(order[start : start + block], key=lengths.__getitem__)
        batches += [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    return [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]


class _LengthGroupedSampler:
    """`length_grouped_batches`, retiré à chaque epoch, sous la forme attendue par `DataLoader`."""

    def __init__(self, lengths: Sequence[int], batch_size: int, generator: torch.Generator):
        self.lengths, self.batch_size, self.generator = lengths, batch_size, generator

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(length_grouped_batches(self.lengths, self.batch_size, self.generator))


def _new_layers(model) -> list[torch.nn.Module]:
    """Les couches de la tête, neuves : `classifier`, précédée de `pre_classifier` chez DistilBERT."""
    return [getattr(model, name) for name in ("pre_classifier", "classifier") if hasattr(model, name)]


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

    @classmethod
    def for_retraining(cls, vocabulary: Sequence[str]) -> BertSuggester:
        """Le réglage du réentraînement : DistilBERT sur un grand vocabulaire, toujours de zéro (#31)."""
        return cls(vocabulary, hyperparameters=RETRAINING_HYPERPARAMETERS)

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

    def _batches(
        self, titles: Sequence[str], tags: Sequence[Sequence[str]], generator: torch.Generator
    ) -> DataLoader:
        """Les paquets d'entraînement (`input_ids`, `attention_mask`, cibles), retirés à chaque epoch."""
        hp = self.hyperparameters
        if not hp.group_by_length:
            encoded = self._encode(titles)
            return DataLoader(
                TensorDataset(encoded["input_ids"], encoded["attention_mask"], self._targets(tags)),
                batch_size=hp.batch_size,
                shuffle=True,
                generator=generator,
            )

        encoded = self._tokenizer(list(titles), truncation=True, max_length=hp.max_length)["input_ids"]
        sequences = [torch.tensor(ids) for ids in encoded]

        def collate(rows: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            chosen = [sequences[row] for row in rows]
            input_ids = pad_sequence(chosen, batch_first=True, padding_value=self._tokenizer.pad_token_id)
            attention_mask = pad_sequence([torch.ones_like(ids) for ids in chosen], batch_first=True)
            # Cibles construites par paquet : pour tous les titres, la matrice prendrait des centaines de Mo.
            return input_ids, attention_mask, self._targets([tags[row] for row in rows])

        return DataLoader(
            range(len(sequences)),
            batch_sampler=_LengthGroupedSampler([len(ids) for ids in sequences], hp.batch_size, generator),
            collate_fn=collate,
            generator=generator,
        )

    @torch.no_grad()
    def _init_head(self, train_tags: Sequence[Sequence[str]]) -> None:
        """Fait partir le score de chaque tag de sa fréquence dans l'entraînement."""
        counts = Counter(tag for tags in train_tags for tag in set(tags))
        frequencies = torch.tensor([counts[tag] / len(train_tags) for tag in self.vocabulary])
        self._model.classifier.bias.copy_(torch.logit(frequencies, eps=MIN_FREQUENCY))
        self._model.classifier.weight.mul_(HEAD_WEIGHT_SCALE)

    def _training_config(self, data: Sequence, k: int) -> dict:
        """Ce qui doit être identique pour qu'une reprise donne le même entraînement."""
        fingerprint = hashlib.sha256(json.dumps(data, ensure_ascii=False).encode("utf-8")).hexdigest()
        settings = asdict(self.hyperparameters)
        return {
            **{name: value for name, value in settings.items() if value or name not in LATER_SETTINGS},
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
        """Fine-tune l'encodeur et garde l'epoch au meilleur F1 micro de validation.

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

        if hp.init_head_from_frequencies:
            self._init_head(train_tags)

        loader_generator = torch.Generator().manual_seed(self.seed)
        batches = self._batches(train_titles, train_tags, loader_generator)
        head = [p for layer in _new_layers(self._model) for p in layer.parameters()]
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
            # Pas de `token_type_ids` : BERT les met à zéro lui-même, DistilBERT n'en a pas.
            logits = self._model(
                input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
            ).logits
            scores = torch.sigmoid(logits)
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

    def save_onnx(self, directory: str | Path, data_revision: str | None = None) -> None:
        """Écrit l'artefact `bert-onnx` (int8, servi sans torch), sans modifier ce modèle.

        Le modèle servi donne des scores un peu différents de `suggest` : évaluez l'artefact relu.
        """
        if self._model is None:
            raise RuntimeError("le modèle n'est pas entraîné")
        from tag_suggest.models.onnx_export import export_onnx  # onnx ne sert qu'ici

        export_onnx(
            self._model,
            self._tokenizer,
            self.vocabulary,
            self.hyperparameters.max_length,
            directory,
            data_revision=data_revision,
        )

    @classmethod
    def load(cls, directory: str | Path, vocabulary: Sequence[str]) -> BertSuggester:
        """Recharge ce que `save` a écrit ; le chargeur a déjà vérifié id2label contre le vocabulaire."""
        suggester = cls(vocabulary)
        suggester._tokenizer = AutoTokenizer.from_pretrained(directory)
        suggester._model = AutoModelForSequenceClassification.from_pretrained(directory).to(suggester.device)
        return suggester
