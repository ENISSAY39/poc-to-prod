"""Réentraîner un modèle et le comparer au modèle publié (ADR-0016) : tout sauf la ligne de commande.

Pour un modèle, `retrain_model` évalue le modèle publié sur les deux test sets du dataset (historique
et récent), entraîne le nouveau modèle sur le même dataset, l'évalue de même, mesure la mémoire du
modèle classique, puis applique le seuil d'acceptation (`acceptance.decide`). Rien n'est publié : le
résultat est un `ModelOutcome`, qui dit où est l'artefact du nouveau modèle et ce qui a été décidé. La
publication, quand elle existera, n'aura qu'à lire ces `ModelOutcome`.

Les mêmes fonctions de `metrics.py` jugent l'ancien et le nouveau modèle, sur les mêmes posts.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tag_suggest import acceptance, memory, prepare, training
from tag_suggest.models import ArtifactError, load_artifact
from tag_suggest.models.artifact import read_manifest

METRIC_NAMES = ("precision@3", "recall@3", "f1_micro", "f1_macro")
MEMORY_TITLES = 1000  # titres traités par le processus de mesure de la mémoire


class RetrainError(Exception):
    """Le réentraînement ne peut pas continuer ; le message dit quoi corriger."""


@dataclass(frozen=True)
class Scores:
    """Les métriques d'un modèle sur les deux test sets ; `recent` est `None` sans test récent."""

    historical: dict[str, float]
    recent: dict[str, float] | None


@dataclass(frozen=True)
class ModelOutcome:
    """Le résultat du réentraînement d'un modèle : ce qu'il faut pour publier, ou pour s'en abstenir."""

    model: str
    candidate_dir: Path  # l'artefact du nouveau modèle (ADR-0007), complet et chargeable
    old: Scores
    new: Scores
    decision: acceptance.Decision
    memory_mb: float | None = None  # pic mémoire du modèle classique ; `None` : non mesuré (BERT)
    forced: bool = False  # passé outre le refus (`--force`)
    published_revision: str | None = None  # révision du Hub, une fois le modèle publié


def score_published(artifact_dir: Path, dataset: prepare.PreparedDataset) -> Scores:
    """Évalue le modèle publié (son artefact téléchargé) sur les deux test sets du dataset."""
    try:
        suggester = load_artifact(artifact_dir)
    except ArtifactError as error:
        raise RetrainError(f"le modèle publié de {artifact_dir} est inutilisable : {error}") from None
    if list(suggester.vocabulary) != list(dataset.vocabulary):
        raise RetrainError(
            f"le modèle publié de {artifact_dir} ne suggère pas les mêmes tags que le dataset "
            f"({len(suggester.vocabulary)} contre {len(dataset.vocabulary)} tags, ou un autre ordre) : "
            "la comparaison n'aurait pas de sens (le vocabulaire est inchangé pour ce réentraînement)"
        )
    return Scores(
        historical=training.evaluate_suggester(suggester, dataset.test, dataset.vocabulary),
        recent=(
            training.evaluate_suggester(suggester, dataset.recent, dataset.vocabulary)
            if len(dataset.recent)
            else None
        ),
    )


def memory_titles(dataset: prepare.PreparedDataset, count: int = MEMORY_TITLES) -> list[str]:
    """`count` titres du dataset (les plus récents d'abord), répétés si le dataset en a moins."""
    titles = [
        title
        for part in (dataset.recent, dataset.test, dataset.val, dataset.train)
        for title in part["title"].tolist()
    ]
    return list(itertools.islice(itertools.cycle(titles), count))


def retrain_model(
    model: str,
    dataset: prepare.PreparedDataset,
    *,
    published_dir: Path,
    candidates_dir: Path,
    checkpoints_dir: Path | None = None,
    resume: bool = False,
    hyperparameters=None,
    memory_limit_mb: float = acceptance.MEMORY_LIMIT_MB,
) -> ModelOutcome:
    """Compare un nouveau modèle à son modèle publié (`published_dir/<model>`) et décide.

    Le nouvel artefact est écrit dans `candidates_dir/<model>`, jamais dans `lab1/artifacts/`.
    """
    # D'abord : un modèle publié inutilisable doit échouer avant un long entraînement.
    old = score_published(published_dir / model, dataset)
    candidate = candidates_dir / model
    trained = training.train_and_save(
        model,
        dataset,
        candidate,
        seed=dataset.seed,
        data_revision=dataset.revision,
        checkpoints_dir=checkpoints_dir,
        resume=resume,
        hyperparameters=hyperparameters,
    )
    new = Scores(historical=trained.historical, recent=trained.recent)

    peak_mb, memory_error = None, None
    if model == "classic":  # BERT n'est pas servi en ligne (ADR-0014) : seul le classique a une limite
        try:
            peak_mb = memory.measure_peak_memory(candidate, memory_titles(dataset)).peak_mb
        except memory.MemoryMeasureError as error:
            memory_error = str(error)

    decision = acceptance.decide(
        old_historical=old.historical["f1_micro"],
        new_historical=new.historical["f1_micro"],
        old_recent=old.recent["f1_micro"] if old.recent else None,
        new_recent=new.recent["f1_micro"] if new.recent else None,
        memory_mb=peak_mb,
        memory_limit_mb=memory_limit_mb,
        memory_error=memory_error,
    )
    return ModelOutcome(
        model=model, candidate_dir=candidate, old=old, new=new, decision=decision, memory_mb=peak_mb
    )


def comparison_table(outcome: ModelOutcome) -> str:
    """Le tableau ancien contre nouveau d'un modèle, puis sa décision, en texte."""
    rows = [("test", "métrique", "ancien", "nouveau", "écart")]
    for label, old, new in (
        ("historique", outcome.old.historical, outcome.new.historical),
        ("récent", outcome.old.recent, outcome.new.recent),
    ):
        if old is None or new is None:
            rows.append((label, "(pas de test récent)", "", "", ""))
            continue
        for name in METRIC_NAMES:
            change = new[name] - old[name]
            rows.append((label, name, f"{old[name]:.4f}", f"{new[name]:.4f}", f"{change:+.4f}"))
    widths = [max(len(row[column]) for row in rows) for column in range(5)]

    def line(row: tuple[str, ...]) -> str:
        cells = [
            cell.ljust(width) if column < 2 else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(row, widths, strict=True))
        ]
        return "  " + "  ".join(cells)

    memory_text = f"{outcome.memory_mb:.0f} Mo" if outcome.memory_mb is not None else "non mesurée"
    verdict = "accepté" if outcome.decision.accepted else "refusé"
    return "\n".join(
        [
            *map(line, rows),
            f"  mémoire (pic, {MEMORY_TITLES} titres) : {memory_text}",
            f"  décision : {verdict} ({outcome.decision.reason})",
        ]
    )


def history_record(
    outcome: ModelOutcome,
    dataset: prepare.PreparedDataset,
    *,
    date: str,
    dataset_hub_revision: str | None,
    baseline_revision: str | None,
) -> dict[str, Any]:
    """La ligne de l'historique des métriques (JSON Lines) d'un modèle réentraîné."""
    return {
        "date": date,
        "model": outcome.model,
        "commit": read_manifest(outcome.candidate_dir).git_commit,
        "data": {"revision": dataset.revision, "hub_revision": dataset_hub_revision},
        "baseline_revision": baseline_revision,
        "n_test": {"historical": len(dataset.test), "recent": len(dataset.recent)},
        "old": {"historical_test": outcome.old.historical, "recent_test": outcome.old.recent},
        "new": {"historical_test": outcome.new.historical, "recent_test": outcome.new.recent},
        "memory_peak_mb": None if outcome.memory_mb is None else round(outcome.memory_mb, 1),
        "decision": "accepted" if outcome.decision.accepted else "refused",
        "reason": outcome.decision.reason,
        "forced": outcome.forced,
        "published_revision": outcome.published_revision,
    }


def selected_models(names: Sequence[str] | None, all_names: Sequence[str]) -> list[str]:
    """Les modèles à réentraîner, dans l'ordre canonique, sans doublon (tous si `names` est vide)."""
    return [name for name in all_names if not names or name in names]
