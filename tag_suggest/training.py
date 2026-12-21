"""Entraîner un suggesteur, l'évaluer et sauvegarder son artefact : ce que `tag-suggest-train` et
`tag-suggest-retrain` font de la même façon (ADR-0016).

L'artefact est celui de l'ADR-0007 (modèle, manifeste, `metrics.json`, `test_post_ids.json`). Les clés
de `metrics.json` désignent le test historique (le test set du premier entraînement), de sorte que
l'API et l'interface les lisent comme avant ; le test récent, quand le dataset en a un, y est ajouté
dans un objet à part, `recent_test`.

Un BERT entraîné sur un dataset préparé est servi en ONNX int8 (`bert-onnx`) : ses métriques sont celles
de cet artefact, relu comme en service, et non celles du modèle torch dont il est tiré.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tag_suggest import data, metrics
from tag_suggest.models import ArtifactError, load_artifact, suggester_class
from tag_suggest.models.artifact import MANIFEST_FILE

K = 3  # nombre de tags suggérés, donc évalués

# Fichiers écrits par type d'artefact, plus ceux de tout artefact : les seuls qu'un nouvel artefact peut
# effacer dans un dossier existant.
COMMON_FILES = frozenset({MANIFEST_FILE, "metrics.json", "test_post_ids.json"})
MODEL_FILES = {
    "classic": frozenset({"model.joblib"}),
    "bert": frozenset(
        {
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            # écrits par d'anciennes versions de transformers
            "added_tokens.json",
            "special_tokens_map.json",
            "vocab.txt",
        }
    ),
    "bert-onnx": frozenset({"model.onnx", "model.onnx.data", "tokenizer.json"}),
}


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


def _stale_files(output: Path, artifact_type: str) -> list[Path]:
    """Les fichiers de `output` laissés par un artefact d'un autre type que `artifact_type`."""
    others = frozenset().union(*MODEL_FILES.values()) - MODEL_FILES[artifact_type]
    return [output / name for name in sorted(others) if (output / name).is_file()]


def _check_output(output: Path, artifact_type: str) -> None:
    """Refuse, avant des heures d'entraînement, un dossier où il faudrait effacer les fichiers d'autrui."""
    stale = _stale_files(output, artifact_type)
    if stale and not (output / MANIFEST_FILE).exists():
        raise ArtifactError(
            f"{output} contient {', '.join(path.name for path in stale)} mais pas de {MANIFEST_FILE} : ce "
            "n'est pas un artefact reconnu, rien n'y est effacé. Videz-le ou choisissez un autre dossier."
        )


def _install(staging: Path, output: Path, artifact_type: str) -> None:
    """Déplace un artefact complet dans `output`, à la place du précédent.

    Le manifeste part en premier et arrive en dernier : une interruption laisse un dossier que le
    chargeur refuse, jamais un mélange de deux artefacts qu'il accepterait.
    """
    output.mkdir(parents=True, exist_ok=True)
    stale = _stale_files(output, artifact_type)
    (output / MANIFEST_FILE).unlink(missing_ok=True)
    for path in stale:
        path.unlink()
    for path in sorted(staging.iterdir(), key=lambda path: path.name == MANIFEST_FILE):
        os.replace(path, output / path.name)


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
    d'un dataset au vocabulaire tiré des données (ADR-0017), où chaque modèle a son propre réglage ;
    BERT y donne un artefact `bert-onnx`.

    L'artefact est écrit et évalué à côté, puis mis en place : en cas d'échec, `output` garde le précédent.
    """
    output = Path(output)
    min_tag_examples = getattr(dataset, "min_tag_examples", None)  # seul un dataset préparé en a un
    retraining = min_tag_examples is not None
    artifact_type = "bert-onnx" if model_name == "bert" and retraining else model_name
    _check_output(output, artifact_type)

    suggester = suggester_class(model_name)
    if not retraining:
        model = suggester(dataset.vocabulary)
    elif model_name == "classic":
        model = suggester.for_retraining(dataset.vocabulary, n_jobs=n_jobs)
    else:
        model = suggester.for_retraining(dataset.vocabulary)
    # Seul BERT écrit des checkpoints.
    options = {"checkpoint_dir": checkpoints_dir, "resume": resume} if model_name == "bert" else {}
    model.fit(
        dataset.train["title"].tolist(),
        dataset.train["tags"].tolist(),
        dataset.val["title"].tolist(),
        dataset.val["tags"].tolist(),
        **options,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    # À côté de `output`, donc sur le même disque : la mise en place ne fait que renommer.
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        # Modèle + manifeste (vocabulaire, versions, date, commit, révision des données).
        if artifact_type == "bert-onnx":
            model.save_onnx(staging, data_revision=data_revision)
            served = load_artifact(staging)
        else:
            model.save(staging, data_revision=data_revision)
            served = model

        historical = evaluate_suggester(served, dataset.test, dataset.vocabulary)
        recent_posts = getattr(dataset, "recent", None)  # seul un dataset préparé a un test récent
        recent = (
            evaluate_suggester(served, recent_posts, dataset.vocabulary)
            if recent_posts is not None and len(recent_posts)
            else None
        )
        results = {
            **historical,
            **model.summary(),
            "coverage": dataset.coverage,
            "vocabulary_size": len(dataset.vocabulary),
            **({"min_tag_examples": min_tag_examples} if retraining else {}),
            "seed": seed,
            **({"data_revision": data_revision} if data_revision else {}),
            "n_train": len(dataset.train),
            "n_val": len(dataset.val),
            "n_test": len(dataset.test),
            **({"recent_test": {**recent, "n_test": len(recent_posts)}} if recent is not None else {}),
        }
        (staging / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        # Permet de vérifier que deux modèles ont été évalués sur le même test set.
        test_ids = sorted(int(i) for i in dataset.test["post_id"])
        (staging / "test_post_ids.json").write_text(json.dumps(test_ids), encoding="utf-8")
        del served  # Windows ne déplace pas un fichier de poids encore projeté en mémoire
        _install(staging, output, artifact_type)
    return TrainedModel(results=results, historical=historical, recent=recent)
