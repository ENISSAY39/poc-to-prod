"""Régression logistique one-vs-rest à coefficients creux, pour un grand vocabulaire (ADR-0017).

Un one-vs-rest dense coûte (nombre de tags × nombre de features) nombres : 1 000 tags et 100 000
features font 800 Mo en float64, plus que les 512 Mo du service. On entraîne donc la même
régression logistique par tag (liblinear, sur les mêmes features), puis on ne garde, pour chaque
tag, que ses `max_weights` poids de plus grande valeur absolue, en float32, dans une matrice
creuse. La taille du modèle est alors bornée par (nombre de tags × `max_weights`).

Cet estimateur est la dernière étape du pipeline scikit-learn d'un artefact classique : son nom de
module est dans `model.joblib`, ne le déplacez pas sans réentraîner.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy import sparse
from scipy.special import expit
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

# En dessous, lancer des processus coûte plus cher que d'entraîner les tags à la suite.
MIN_TAGS_FOR_PARALLELISM = 32
CONSTANT_LOGIT = 30.0  # un tag porté par tous les posts, ou par aucun : probabilité ≈ 1 ou ≈ 0


def _fit_tag(X, positives: np.ndarray, C: float, max_weights: int, random_state: int):
    """La régression logistique d'un tag : indices et valeurs des poids gardés, et l'ordonnée."""
    y = np.zeros(X.shape[0], dtype=np.int8)
    y[positives] = 1
    if len(positives) in (0, X.shape[0]):
        empty = np.empty(0, dtype=np.int32)
        return empty, empty.astype(np.float32), CONSTANT_LOGIT if len(positives) else -CONSTANT_LOGIT
    model = LogisticRegression(
        C=C, solver="liblinear", dual=True, max_iter=1000, random_state=random_state
    ).fit(X, y)
    weights = model.coef_[0]
    if len(weights) > max_weights:
        kept = np.sort(np.argpartition(-np.abs(weights), max_weights - 1)[:max_weights])
    else:
        kept = np.arange(len(weights))
    values = weights[kept].astype(np.float32)
    nonzero = values != 0
    return kept[nonzero].astype(np.int32), values[nonzero], float(model.intercept_[0])


class SparseLogisticOvR(BaseEstimator):
    """Une régression logistique par tag, aux coefficients creux : `coef_` (features × tags)."""

    def __init__(self, C: float = 1.0, max_weights: int = 5000, n_jobs: int = 1, random_state: int = 0):
        self.C = C
        self.max_weights = max_weights
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, Y) -> SparseLogisticOvR:
        """`X` : matrice creuse (posts × features) ; `Y` : indicatrice (posts × tags)."""
        # liblinear travaille en float64 : la conversion est faite une fois, pas une fois par tag.
        X = sparse.csr_matrix(X, dtype=np.float64, copy=True)
        # Forme canonique d'abord : partagée en lecture seule entre les processus, la matrice ne
        # pourrait plus être réordonnée.
        X.sum_duplicates()
        Y = sparse.csc_matrix(Y)
        n_tags = Y.shape[1]
        jobs = self.n_jobs if n_tags >= MIN_TAGS_FOR_PARALLELISM else 1
        columns = Parallel(n_jobs=jobs)(
            delayed(_fit_tag)(
                X,
                Y.indices[Y.indptr[j] : Y.indptr[j + 1]][Y.data[Y.indptr[j] : Y.indptr[j + 1]] != 0],
                self.C,
                self.max_weights,
                self.random_state,
            )
            for j in range(n_tags)
        )
        indptr = np.cumsum([0, *(len(indices) for indices, _, _ in columns)])
        weights = sparse.csc_matrix(
            (
                np.concatenate([values for _, values, _ in columns]),
                np.concatenate([indices for indices, _, _ in columns]),
                indptr,
            ),
            shape=(X.shape[1], n_tags),
        )
        # Par lignes (features) : le produit avec la ligne creuse d'un titre ne lit que ses features.
        self.coef_ = weights.tocsr()
        self.intercept_ = np.array([intercept for _, _, intercept in columns], dtype=np.float32)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probabilité de chaque tag (posts × tags), chacune indépendante des autres."""
        scores = sparse.csr_matrix(X, dtype=np.float32) @ self.coef_
        return expit(scores.toarray() + self.intercept_)
