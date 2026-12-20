"""La régression logistique one-vs-rest à coefficients creux des grands vocabulaires (ADR-0017)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from tag_suggest.models import load_artifact
from tag_suggest.models.classic import ClassicSuggester
from tag_suggest.models.linear import SparseLogisticOvR


def random_problem(n_posts=200, n_features=60, n_tags=5, density=0.2, seed=0):
    rng = np.random.default_rng(seed)
    X = sparse.random(n_posts, n_features, density=density, format="csr", random_state=seed)
    Y = (rng.random((n_posts, n_tags)) < 0.3).astype(int)
    return X, sparse.csr_matrix(Y)


def test_keeping_every_weight_gives_the_probabilities_of_the_dense_one_vs_rest():
    X, Y = random_problem()
    dense = OneVsRestClassifier(
        LogisticRegression(C=4, solver="liblinear", dual=True, max_iter=1000, random_state=0)
    ).fit(X, Y.toarray())

    model = SparseLogisticOvR(C=4, max_weights=X.shape[1]).fit(X, Y)

    assert model.predict_proba(X) == pytest.approx(dense.predict_proba(X), abs=1e-4)


def test_each_tag_keeps_its_largest_weights_only():
    X, Y = random_problem()
    full = SparseLogisticOvR(max_weights=X.shape[1]).fit(X, Y).coef_.toarray()

    model = SparseLogisticOvR(max_weights=7).fit(X, Y)

    kept = model.coef_.toarray()
    assert model.coef_.shape == (X.shape[1], Y.shape[1]) and model.coef_.dtype == np.float32
    for tag in range(Y.shape[1]):
        largest = set(np.argsort(-np.abs(full[:, tag]))[:7])
        assert set(np.flatnonzero(kept[:, tag])) == largest
        assert kept[list(largest), tag] == pytest.approx(full[list(largest), tag], abs=1e-6)


def test_a_tag_of_every_post_or_of_none_has_a_constant_probability():
    X, _ = random_problem()
    Y = np.zeros((X.shape[0], 2), dtype=int)
    Y[:, 0] = 1

    probabilities = SparseLogisticOvR().fit(X, sparse.csr_matrix(Y)).predict_proba(X)

    assert probabilities[:, 0] == pytest.approx(1.0) and probabilities[:, 1] == pytest.approx(0.0, abs=1e-9)


def test_training_in_parallel_gives_the_same_model():
    # Assez gros (plus de 1 Mo) pour que joblib partage la matrice en lecture seule entre les
    # processus, et pas sous forme canonique (indices dans le désordre), comme une union de features.
    X, Y = random_problem(n_posts=3000, n_features=400, n_tags=40, density=0.2)
    order = np.concatenate(
        [np.arange(end - 1, start - 1, -1) for start, end in zip(X.indptr[:-1], X.indptr[1:])]
    )
    unsorted = sparse.csr_matrix((X.data[order], X.indices[order], X.indptr), shape=X.shape)
    assert unsorted.data.nbytes > 2**20 and not unsorted.has_sorted_indices

    parallel = SparseLogisticOvR(max_weights=50, n_jobs=2).fit(unsorted, Y)
    alone = SparseLogisticOvR(max_weights=50, n_jobs=1).fit(X, Y)

    assert parallel.predict_proba(X[:20]) == pytest.approx(alone.predict_proba(X[:20]), abs=1e-4)


def retraining_data():
    phrases = {"python": "sort a python list", "java": "java stream filter", "go": "go channel select"}
    titles = [f"{phrase} number {i}" for phrase in phrases.values() for i in range(20)]
    tags = [[tag] for tag in phrases for _ in range(20)]
    return titles, tags


def test_the_retraining_profile_saves_an_artifact_that_suggests_the_same_tags(tmp_path):
    titles, tags = retraining_data()
    vocabulary = ["python", "java", "go"]
    model = ClassicSuggester.for_retraining(vocabulary).fit(titles, tags, titles, tags)

    model.save(tmp_path)
    loaded = load_artifact(tmp_path)

    assert loaded.suggest(titles, 3) == model.suggest(titles, 3)
    assert [ranking[0][0] for ranking in loaded.suggest(titles, 1)] == [tag for (tag,) in tags]
    assert model.summary()["max_weights_per_tag"] == 5000
    classifier = loaded._pipeline.named_steps["classifier"]
    assert isinstance(classifier, SparseLogisticOvR) and sparse.issparse(classifier.coef_)


def test_the_suggestions_of_many_titles_do_not_depend_on_the_internal_chunks():
    titles, tags = retraining_data()
    model = ClassicSuggester.for_retraining(["python", "java", "go"]).fit(titles, tags, titles, tags)
    many = titles * 20  # 1 200 titres : plusieurs paquets

    suggestions = model.suggest(many, 2)

    assert len(suggestions) == len(many)
    assert suggestions[: len(titles)] == suggestions[-len(titles) :] == model.suggest(titles, 2)


def test_the_profile_of_the_lab_keeps_dense_coefficients():
    titles, tags = retraining_data()

    model = ClassicSuggester(["python", "java", "go"], C_grid=(1,)).fit(titles, tags, titles, tags)

    assert isinstance(model._pipeline.named_steps["classifier"], OneVsRestClassifier)
    assert "max_weights_per_tag" not in model.summary()
