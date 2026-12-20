"""Entraîner un suggesteur, l'évaluer et sauvegarder son artefact : ce que `tag-suggest-train` et
`tag-suggest-retrain` font de la même façon (ADR-0016).

L'artefact est celui de l'ADR-0007 (modèle, manifeste, `metrics.json`, `test_post_ids.json`). Les clés
de `metrics.json` désignent le test historique (le test set du premier entraînement), de sorte que
l'API et l'interface les lisent comme avant ; le test récent, quand le dataset en a un, y est ajouté
dans un objet à part, `recent_test`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tag_suggest import data, metrics
from tag_suggest.models import suggester_class

K = 3  # nombre de tags suggérés, donc évalués


@dataclass
class TrainedModel:
    """Un modèle entraîné et sauvegardé, avec ses métriques sur les tests de son dataset."""

    results: dict[str, Any]  # le contenu de metrics.json
    historical: dict[str, float]  # métriques du test historique
    recent: dict[str, float] | None  # métriques du test récent, `None` si le dataset n'en a pas


def evaluate_suggester(suggester, posts: pd.DataFrame, vocabulary: list[str], k: int = K) -> dict[str, float]:
    """Les quatre métriques (metrics.py) d'un suggesteur sur des posts (colonnes `title` et `tags`)."""
    suggested = metrics.tags_only(suggester.suggest(posts["title"].tolist(), k))
    return metrics.evaluate(posts["tags"].tolist(), suggested, vocabulary, k)


def train_and_save(
    model_name: str,
    dataset: data.Dataset,
    output: str | Path,
    *,
    seed: int,
    data_revision: str | None = None,
    checkpoints_dir: str | Path | None = None,
    resume: bool = False,
    n_jobs: int | None = None,
) -> TrainedModel:
    """Entraîne `model_name` sur `dataset.train`, l'évalue sur ses tests et écrit l'artefact dans `output`.

    `checkpoints_dir` et `resume` ne valent que pour BERT (ADR-0008) : lève `CheckpointError` si une
    reprise demandée ne correspond pas à l'entraînement. `n_jobs` ne vaut que pour le modèle classique
    d'un dataset au vocabulaire tiré des données (ADR-0017), qui a son propre réglage.
    """
    min_tag_examples = getattr(dataset, "min_tag_examples", None)  # seul un dataset préparé en a un
    suggester = suggester_class(model_name)
    if model_name == "classic" and min_tag_examples is not None:
        model = suggester.for_retraining(dataset.vocabulary, n_jobs=n_jobs)
    else:
        model = suggester(dataset.vocabulary)
    # Seul BERT écrit des checkpoints.
    options = {"checkpoint_dir": checkpoints_dir, "resume": resume} if model_name == "bert" else {}
    model.fit(
        dataset.train["title"].tolist(),
        dataset.train["tags"].tolist(),
        dataset.val["title"].tolist(),
        dataset.val["tags"].tolist(),
        **options,
    )

    historical = evaluate_suggester(model, dataset.test, dataset.vocabulary)
    recent_posts = getattr(dataset, "recent", None)  # seul un dataset préparé a un test récent
    recent = (
        evaluate_suggester(model, recent_posts, dataset.vocabulary)
        if recent_posts is not None and len(recent_posts)
        else None
    )
    results = {
        **historical,
        **model.summary(),
        "coverage": dataset.coverage,
        "vocabulary_size": len(dataset.vocabulary),
        **({"min_tag_examples": min_tag_examples} if min_tag_examples is not None else {}),
        "seed": seed,
        **({"data_revision": data_revision} if data_revision else {}),
        "n_train": len(dataset.train),
        "n_val": len(dataset.val),
        "n_test": len(dataset.test),
        **({"recent_test": {**recent, "n_test": len(recent_posts)}} if recent is not None else {}),
    }

    output = Path(output)
    # Modèle + manifeste (vocabulaire, versions, date, commit, révision des données).
    model.save(output, data_revision=data_revision)
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Permet de vérifier que deux modèles ont été évalués sur le même test set.
    test_ids = sorted(int(i) for i in dataset.test["post_id"])
    (output / "test_post_ids.json").write_text(json.dumps(test_ids), encoding="utf-8")
    return TrainedModel(results=results, historical=historical, recent=recent)
