"""Réentraîner le modèle classique et le comparer au modèle publié (ADR-0016), sans la ligne de commande.

Seul le modèle classique est réentraîné : BERT n'est pas servi en production (ADR-0014), le BERT publié
reste tel qu'il est dans la révision épinglée.

`retrain_model` évalue le modèle publié sur les deux test sets du dataset (historique et récent),
entraîne le nouveau modèle sur le même dataset, l'évalue de même, mesure sa mémoire, puis applique le
seuil d'acceptation (`acceptance.decide`). Rien n'est publié : le résultat est un `ModelOutcome`, qui
dit où est l'artefact du nouveau modèle et ce qui a été décidé. La publication, quand elle existera,
n'aura qu'à lire ce `ModelOutcome`.

Les mêmes fonctions de `metrics.py` jugent l'ancien et le nouveau modèle, sur les mêmes posts et les
mêmes bonnes réponses : les tags de ces posts présents dans le vocabulaire du dataset (ADR-0017). Le
modèle publié peut en connaître moins (ou d'autres) : un tag qu'il ne connaît pas est simplement un
tag qu'il ne suggère jamais. À titre informatif, les deux modèles sont aussi jugés sur les seuls tags
que le modèle publié connaît (`Restricted`) ; le seuil d'acceptation n'en tient pas compte.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tag_suggest import acceptance, data, memory, metrics, prepare, training
from tag_suggest.models import ArtifactError, load_artifact
from tag_suggest.models.artifact import read_manifest

MODEL = "classic"  # le seul modèle réentraîné ; c'est aussi le champ `model` de l'historique
METRIC_NAMES = ("precision@3", "recall@3", "f1_micro", "f1_macro")
MEMORY_TITLES = 1000  # titres traités par le processus de mesure de la mémoire
RANKING_CHUNK = 256  # titres dont on demande le classement complet d'un coup (scores restreints)


class RetrainError(Exception):
    """Le réentraînement ne peut pas continuer ; le message dit quoi corriger."""


@dataclass(frozen=True)
class Scores:
    """Les métriques d'un modèle sur les deux test sets ; `recent` est `None` sans test récent."""

    historical: dict[str, float]
    recent: dict[str, float] | None


@dataclass(frozen=True)
class Restricted:
    """Les scores sur les seuls tags que le modèle publié connaît, à titre informatif.

    Les bonnes réponses sont restreintes à ces tags (les posts qui n'en ont aucun sont écartés), et
    chaque modèle suggère ses 3 meilleurs tags parmi eux seuls.
    """

    tags: int
    n_historical: int
    n_recent: int
    old: Scores
    new: Scores


@dataclass(frozen=True)
class ModelOutcome:
    """Le résultat du réentraînement d'un modèle : ce qu'il faut pour publier, ou pour s'en abstenir."""

    model: str
    candidate_dir: Path  # l'artefact du nouveau modèle (ADR-0007), complet et chargeable
    old: Scores
    new: Scores
    decision: acceptance.Decision
    memory_mb: float | None = None  # pic mémoire ; `None` si la mesure a échoué (le modèle est alors refusé)
    forced: bool = False  # passé outre le refus (`--force`)
    published_revision: str | None = None  # révision du Hub, une fois le modèle publié
    old_vocabulary_size: int = 0
    new_vocabulary_size: int = 0
    lost_tags: tuple[str, ...] = ()  # tags du modèle publié absents du nouveau vocabulaire
    restricted: Restricted | None = None  # `None` si les deux modèles connaissent les mêmes tags


def load_published(artifact_dir: Path):
    """Le suggesteur du modèle publié (son artefact téléchargé)."""
    try:
        return load_artifact(artifact_dir)
    except ArtifactError as error:
        raise RetrainError(f"le modèle publié de {artifact_dir} est inutilisable : {error}") from None


def score(suggester, dataset: prepare.PreparedDataset) -> Scores:
    """Évalue un modèle sur les deux test sets du dataset, d'après le vocabulaire du dataset."""
    return Scores(
        historical=training.evaluate_suggester(suggester, dataset.test, dataset.vocabulary),
        recent=(
            training.evaluate_suggester(suggester, dataset.recent, dataset.vocabulary)
            if len(dataset.recent)
            else None
        ),
    )


def _evaluate_among(suggester, posts, tags: list[str]) -> tuple[dict[str, float] | None, int]:
    """Les métriques d'un modèle quand seuls `tags` comptent, et le nombre de posts jugés."""
    kept = data.restrict_to_vocabulary(posts, tags)
    if not len(kept):
        return None, 0
    known, titles = set(tags), kept["title"].tolist()
    suggested = []
    for start in range(0, len(titles), RANKING_CHUNK):
        rankings = suggester.suggest(titles[start : start + RANKING_CHUNK], len(suggester.vocabulary))
        suggested.extend([tag for tag, _ in ranking if tag in known][: training.K] for ranking in rankings)
    return metrics.evaluate(kept["tags"].tolist(), suggested, tags, training.K), len(kept)


def score_restricted(old, new, dataset: prepare.PreparedDataset) -> Restricted | None:
    """Les scores sur les tags du modèle publié ; `None` s'ils n'apportent rien (mêmes tags, ou aucun)."""
    published = set(old.vocabulary)
    shared = [tag for tag in dataset.vocabulary if tag in published]
    if not shared or published == set(dataset.vocabulary):
        return None
    old_historical, n_historical = _evaluate_among(old, dataset.test, shared)
    new_historical, _ = _evaluate_among(new, dataset.test, shared)
    if old_historical is None:
        return None
    old_recent, n_recent = _evaluate_among(old, dataset.recent, shared)
    new_recent, _ = _evaluate_among(new, dataset.recent, shared)
    return Restricted(
        tags=len(shared),
        n_historical=n_historical,
        n_recent=n_recent,
        old=Scores(historical=old_historical, recent=old_recent),
        new=Scores(historical=new_historical, recent=new_recent),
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
    dataset: prepare.PreparedDataset,
    *,
    published_dir: Path,
    candidates_dir: Path,
    memory_limit_mb: float = acceptance.MEMORY_LIMIT_MB,
    n_jobs: int | None = None,
) -> ModelOutcome:
    """Compare un nouveau modèle classique au modèle publié (`published_dir/classic`) et décide.

    Le nouvel artefact est écrit dans `candidates_dir/classic`, jamais dans `lab1/artifacts/`.
    """
    # D'abord : un modèle publié inutilisable doit échouer avant un long entraînement.
    published = load_published(published_dir / MODEL)
    old = score(published, dataset)
    candidate = candidates_dir / MODEL
    trained = training.train_and_save(
        MODEL, dataset, candidate, seed=dataset.seed, data_revision=dataset.revision, n_jobs=n_jobs
    )
    new = Scores(historical=trained.historical, recent=trained.recent)
    restricted = score_restricted(published, load_artifact(candidate), dataset)

    peak_mb, memory_error = None, None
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
        model=MODEL,
        candidate_dir=candidate,
        old=old,
        new=new,
        decision=decision,
        memory_mb=peak_mb,
        old_vocabulary_size=len(published.vocabulary),
        new_vocabulary_size=len(dataset.vocabulary),
        lost_tags=tuple(sorted(set(published.vocabulary) - set(dataset.vocabulary))),
        restricted=restricted,
    )


def _comparison_rows(old_scores: Scores, new_scores: Scores) -> list[tuple[str, ...]]:
    """Les lignes (test, métrique, ancien, nouveau, écart) du tableau, en-tête compris."""
    rows = [("test", "métrique", "ancien", "nouveau", "écart")]
    for label, old, new in (
        ("historique", old_scores.historical, new_scores.historical),
        ("récent", old_scores.recent, new_scores.recent),
    ):
        if old is None or new is None:
            rows.append((label, "(pas de test récent)", "", "", ""))
            continue
        for name in METRIC_NAMES:
            change = new[name] - old[name]
            rows.append((label, name, f"{old[name]:.4f}", f"{new[name]:.4f}", f"{change:+.4f}"))
    return rows


def memory_text(outcome: ModelOutcome) -> str:
    return f"{outcome.memory_mb:.0f} Mo" if outcome.memory_mb is not None else "non mesurée"


def verdict_text(outcome: ModelOutcome) -> str:
    """La décision en un mot : accepté, refusé, ou refusé mais publié de force."""
    if outcome.decision.accepted:
        return "accepté"
    return "refusé, publié avec --force" if outcome.forced else "refusé"


def vocabulary_text(outcome: ModelOutcome) -> str:
    text = f"{outcome.old_vocabulary_size} tags (publié) -> {outcome.new_vocabulary_size} tags (nouveau)"
    if outcome.lost_tags:
        shown = ", ".join(outcome.lost_tags[:10]) + (", ..." if len(outcome.lost_tags) > 10 else "")
        text += f" ; {len(outcome.lost_tags)} tag(s) publié(s) absent(s) du nouveau : {shown}"
    return text


def restricted_title(restricted: Restricted) -> str:
    return (
        f"à titre informatif, sur les seuls {restricted.tags} tags du modèle publié "
        f"({restricted.n_historical} posts du test historique, {restricted.n_recent} du récent)"
    )


def _text_table(rows: list[tuple[str, ...]]) -> list[str]:
    widths = [max(len(row[column]) for row in rows) for column in range(5)]

    def line(row: tuple[str, ...]) -> str:
        cells = [
            cell.ljust(width) if column < 2 else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(row, widths, strict=True))
        ]
        return "  " + "  ".join(cells)

    return [line(row) for row in rows]


def comparison_table(outcome: ModelOutcome) -> str:
    """Le tableau ancien contre nouveau d'un modèle, puis sa décision, en texte."""
    lines = [f"  vocabulaire : {vocabulary_text(outcome)}"]
    lines += _text_table(_comparison_rows(outcome.old, outcome.new))
    if outcome.restricted is not None:
        lines.append(f"  {restricted_title(outcome.restricted)} :")
        lines += _text_table(_comparison_rows(outcome.restricted.old, outcome.restricted.new))
    lines += [
        f"  mémoire (pic, {MEMORY_TITLES} titres) : {memory_text(outcome)}",
        f"  décision : {verdict_text(outcome)} ({outcome.decision.reason})",
    ]
    return "\n".join(lines)


def _markdown_table(rows: list[tuple[str, ...]]) -> list[str]:
    lines = ["| " + " | ".join(rows[0]) + " |", "|---|---|--:|--:|--:|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows[1:]]


def comparison_markdown(outcome: ModelOutcome) -> str:
    """Les mêmes tableaux, en Markdown (le corps de la PR) : sans la décision, que la PR dit à part."""
    lines = [f"Vocabulaire : {vocabulary_text(outcome)}.", ""]
    lines += _markdown_table(_comparison_rows(outcome.old, outcome.new))
    if outcome.restricted is not None:
        title = restricted_title(outcome.restricted)
        lines += ["", f"{title[0].upper()}{title[1:]} :", ""]
        lines += _markdown_table(_comparison_rows(outcome.restricted.old, outcome.restricted.new))
    return "\n".join(lines)


def newest_post(dataset: prepare.PreparedDataset) -> str | None:
    """Le jour (`AAAA-MM-JJ`) du post le plus récent du dataset, `None` si aucun post n'est daté."""
    days = [
        date[:10]
        for part in (dataset.train, dataset.val, dataset.test, dataset.recent)
        for date in part["date"]
        if isinstance(date, str) and date
    ]
    return max(days, default=None)


def _restricted_record(restricted: Restricted | None) -> dict[str, Any] | None:
    if restricted is None:
        return None
    return {
        "tags": restricted.tags,
        "n_test": {"historical": restricted.n_historical, "recent": restricted.n_recent},
        "old": {"historical_test": restricted.old.historical, "recent_test": restricted.old.recent},
        "new": {"historical_test": restricted.new.historical, "recent_test": restricted.new.recent},
    }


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
        "data": {
            "revision": dataset.revision,
            "hub_revision": dataset_hub_revision,
            "newest_post": newest_post(dataset),  # la date des données : le post daté le plus récent
        },
        "baseline_revision": baseline_revision,
        "n_test": {"historical": len(dataset.test), "recent": len(dataset.recent)},
        "old": {"historical_test": outcome.old.historical, "recent_test": outcome.old.recent},
        "new": {"historical_test": outcome.new.historical, "recent_test": outcome.new.recent},
        "vocabulary": {
            "old": outcome.old_vocabulary_size,
            "new": outcome.new_vocabulary_size,
            "min_tag_examples": dataset.min_tag_examples,
            "lost": list(outcome.lost_tags),
        },
        "restricted_to_published_tags": _restricted_record(outcome.restricted),
        "memory_peak_mb": None if outcome.memory_mb is None else round(outcome.memory_mb, 1),
        "decision": "accepted" if outcome.decision.accepted else "refused",
        "reason": outcome.decision.reason,
        "forced": outcome.forced,
        "published_revision": outcome.published_revision,
    }
