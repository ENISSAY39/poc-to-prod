"""Modèle classique : TF-IDF (mots + n-grammes de caractères) et régression logistique
one-vs-rest. Voir docs/adr/0001-modele-classique-tfidf-logreg.md.

Deux réglages, un même modèle. Celui du lab 1 (50 tags, quelques milliers de titres) garde tous les
poids. Celui du réentraînement (`for_retraining`, ADR-0017 : plus d'un millier de tags, des dizaines de
milliers de titres) doit tenir dans les 512 Mo du service : features rares écartées, float32, et
pour chaque tag ses seuls plus grands poids (`linear.SparseLogisticOvR`).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from tag_suggest import metrics
from tag_suggest.metrics import Suggestion
from tag_suggest.models.artifact import write_manifest
from tag_suggest.models.linear import SparseLogisticOvR

MODEL_FILE = "model.joblib"
LIBRARIES = ["scikit-learn", "numpy"]  # versions notées dans le manifeste
PREDICT_CHUNK = 512  # titres dont les probabilités sont calculées d'un coup

# Un token est une suite de lettres, chiffres, `#`, `+`, `.` et `-` qui ne finit ni par
# `.` ni par `-` : on garde `c#`, `c++`, `.net` et `asp.net-mvc`, mais `python.` en fin
# de phrase donne `python`.
WORD_TOKEN_PATTERN = r"[\w#+.\-]*[\w#+]"


@dataclass(frozen=True)
class Profile:
    """Réglage de l'entraînement. `max_weights_per_tag=None` : coefficients denses, tous gardés."""

    C_grid: tuple[float, ...]
    min_df_words: int = 1  # un mot (ou une paire) vu dans moins de titres n'est pas une feature
    min_df_chars: int = 1  # de même pour un n-gramme de caractères
    dtype: type = np.float64  # des valeurs TF-IDF
    max_weights_per_tag: int | None = None


LAB_PROFILE = Profile(C_grid=(0.1, 1, 10))
RETRAINING_PROFILE = Profile(
    C_grid=(1, 4), min_df_words=2, min_df_chars=5, dtype=np.float32, max_weights_per_tag=5000
)


def default_jobs() -> int:
    """Processus d'entraînement en parallèle : la moitié des cœurs, 6 au plus."""
    return max(1, min(6, (os.cpu_count() or 2) // 2))


def _features(profile: Profile) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    token_pattern=WORD_TOKEN_PATTERN,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=profile.min_df_words,
                    dtype=profile.dtype,
                ),
            ),
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                    min_df=profile.min_df_chars,
                    dtype=profile.dtype,
                ),
            ),
        ]
    )


class ClassicSuggester:
    """Suggère les tags d'un titre, triés par probabilité de la régression logistique."""

    def __init__(
        self,
        vocabulary: Sequence[str],
        C_grid: Sequence[float] | None = None,
        profile: Profile = LAB_PROFILE,
        n_jobs: int | None = None,
    ):
        self.vocabulary = list(vocabulary)
        self.profile = profile
        self.C_grid = list(profile.C_grid if C_grid is None else C_grid)
        self.n_jobs = n_jobs or default_jobs()  # ne sert qu'aux coefficients creux
        self.C: float | None = None
        self.val_f1_micro_by_C: dict[float, float] = {}
        self._binarizer = MultiLabelBinarizer(classes=self.vocabulary)
        self._pipeline: Pipeline | None = None

    @classmethod
    def for_retraining(cls, vocabulary: Sequence[str], n_jobs: int | None = None) -> ClassicSuggester:
        """Le réglage des grands vocabulaires (réentraînement, ADR-0017)."""
        return cls(vocabulary, profile=RETRAINING_PROFILE, n_jobs=n_jobs)

    def _classifier(self, C: float):
        if self.profile.max_weights_per_tag is None:
            return OneVsRestClassifier(LogisticRegression(C=C, max_iter=1000))
        return SparseLogisticOvR(C=C, max_weights=self.profile.max_weights_per_tag, n_jobs=self.n_jobs)

    def fit(
        self,
        train_titles: Sequence[str],
        train_tags: Sequence[Sequence[str]],
        val_titles: Sequence[str],
        val_tags: Sequence[Sequence[str]],
        k: int = 3,
    ) -> ClassicSuggester:
        """Entraîne un modèle par valeur de C et garde celui au meilleur F1 micro de validation."""
        y_train = self._binarizer.fit_transform(train_tags)
        features = _features(self.profile)
        x_train = features.fit_transform(list(train_titles))  # les mêmes pour toutes les valeurs de C
        best_score = -1.0
        for C in self.C_grid:
            classifier = self._classifier(C).fit(x_train, y_train)
            self._pipeline = Pipeline([("features", features), ("classifier", classifier)])
            suggested = metrics.tags_only(self.suggest(val_titles, k))
            score = metrics.f1_micro(val_tags, suggested, k)
            self.val_f1_micro_by_C[C] = score
            if score > best_score:
                best_score, best_C, best_pipeline = score, C, self._pipeline
        self.C, self._pipeline = best_C, best_pipeline
        return self

    def suggest(self, titles: Sequence[str], k: int = 3) -> list[Suggestion]:
        """Renvoie, pour chaque titre, les k tags les plus probables avec leur probabilité."""
        if self._pipeline is None:
            raise RuntimeError("le modèle n'est pas entraîné")
        titles = list(titles)
        suggestions: list[Suggestion] = []
        # Par paquets : la matrice des probabilités (titres × tags) reste petite.
        for start in range(0, len(titles), PREDICT_CHUNK):
            probabilities = self._pipeline.predict_proba(titles[start : start + PREDICT_CHUNK])
            top = np.argsort(-probabilities, axis=1, kind="stable")[:, :k]
            suggestions.extend(
                [(self.vocabulary[j], float(row[j])) for j in indices]
                for row, indices in zip(probabilities, top)
            )
        return suggestions

    def summary(self) -> dict:
        """Hyperparamètres retenus, pour metrics.json."""
        summary = {
            "C": self.C,
            "val_f1_micro_by_C": {str(C): s for C, s in self.val_f1_micro_by_C.items()},
        }
        if self.profile.max_weights_per_tag is not None:
            summary["max_weights_per_tag"] = self.profile.max_weights_per_tag
        return summary

    def save(self, directory: str | Path, data_revision: str | None = None) -> None:
        """Sauve le seul pipeline scikit-learn et le manifeste (ADR-0007), pas cette classe.

        `data_revision` : révision du dataset d'entraînement, notée dans le manifeste (ADR-0016).
        """
        if self._pipeline is None:
            raise RuntimeError("le modèle n'est pas entraîné")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, directory / MODEL_FILE)
        write_manifest(directory, "classic", self.vocabulary, LIBRARIES, data_revision=data_revision)

    @classmethod
    def load(cls, directory: str | Path, vocabulary: Sequence[str]) -> ClassicSuggester:
        """Recharge le pipeline sauvé par `save` ; le vocabulaire vient du manifeste."""
        suggester = cls(vocabulary)
        suggester._pipeline = joblib.load(Path(directory) / MODEL_FILE)
        return suggester
