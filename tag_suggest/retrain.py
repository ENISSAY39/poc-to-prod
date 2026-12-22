"""Réentraîner les modèles et les comparer aux modèles publiés (ADR-0016), sans la ligne de commande.

`retrain_models` évalue les modèles publiés sur les deux test sets du dataset (historique et récent),
entraîne chaque nouveau modèle sur le même dataset, l'évalue de même, mesure sa mémoire, puis le juge
seul face à son prédécesseur (`acceptance`). Rien n'est publié : chaque modèle donne un `ModelOutcome`,
qui dit où est son artefact et ce qui a été décidé ; `release.py` n'a qu'à le lire.

Les mêmes fonctions de `metrics.py` jugent l'ancien et le nouveau modèle, sur les mêmes posts et les
mêmes bonnes réponses : les tags de ces posts présents dans le vocabulaire du dataset (ADR-0017). Le
modèle publié peut en connaître moins (ou d'autres) : un tag qu'il ne connaît pas est simplement un
tag qu'il ne suggère jamais. À titre informatif, les deux modèles sont aussi jugés sur les seuls tags
que le modèle publié connaît (`Restricted`) ; le seuil d'acceptation n'en tient pas compte.

Un modèle publié d'un autre type que `PUBLISHED_TYPES` n'est pas un prédécesseur : le premier DistilBERT
est montré face au modèle classique servi avec lui (`Reference`), et l'utilisateur juge au merge.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tag_suggest import acceptance, data, memory, metrics, model_card, prepare, training
from tag_suggest.models import ArtifactError, load_artifact
from tag_suggest.models.artifact import read_manifest

# Dans cet ordre : le modèle classique sert de référence au premier BERT. Ces noms sont aussi le champ
# `model` de l'historique.
MODELS = ("classic", "bert")
# Le type d'artefact publié qui vaut prédécesseur : l'ancien `bert` (torch, 50 tags) n'en est pas un.
PUBLISHED_TYPES = {"classic": "classic", "bert": "bert-onnx"}
REFERENCE = "classic"  # le modèle face auquel un premier modèle est montré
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
class Reference:
    """Le modèle face auquel un premier modèle, sans prédécesseur, est montré (à titre informatif)."""

    model: str
    candidate: bool  # `True` : celui de cette exécution, publié avec lui ; `False` : celui déjà publié
    scores: Scores


@dataclass(frozen=True)
class ModelOutcome:
    """Le résultat du réentraînement d'un modèle : ce qu'il faut pour publier, ou pour s'en abstenir."""

    model: str
    candidate_dir: Path  # l'artefact du nouveau modèle (ADR-0007), complet et chargeable
    old: Scores | None  # `None` : premier modèle, sans prédécesseur
    new: Scores
    decision: acceptance.Decision
    memory_mb: float | None = None  # pic mémoire ; `None` si la mesure a échoué (le modèle est alors refusé)
    forced: bool = False  # passé outre le refus (`--force`)
    published_revision: str | None = None  # révision du Hub, une fois le modèle publié
    old_vocabulary_size: int | None = None  # `None` sans prédécesseur
    new_vocabulary_size: int = 0
    lost_tags: tuple[str, ...] = ()  # tags du modèle publié absents du nouveau vocabulaire
    restricted: Restricted | None = None  # `None` si les deux modèles connaissent les mêmes tags
    reference: Reference | None = None  # seulement sans prédécesseur

    @property
    def is_first(self) -> bool:
        """Sans prédécesseur : le seuil de F1 ne s'applique pas, l'utilisateur juge au merge."""
        return self.old is None

    @property
    def to_publish(self) -> bool:
        return self.decision.accepted or self.forced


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


def _evaluate_among(suggester, posts, tags: list[str]) -> dict[str, float] | None:
    """Les métriques d'un modèle quand seuls `tags` comptent ; `None` si aucun post n'en a."""
    kept = data.restrict_to_vocabulary(posts, tags)
    if not len(kept):
        return None
    known, titles = set(tags), kept["title"].tolist()
    suggested = []
    for start in range(0, len(titles), RANKING_CHUNK):
        rankings = suggester.suggest(titles[start : start + RANKING_CHUNK], len(suggester.vocabulary))
        suggested.extend([tag for tag, _ in ranking if tag in known][: training.K] for ranking in rankings)
    return metrics.evaluate(kept["tags"].tolist(), suggested, tags, training.K)


def score_among(suggester, dataset: prepare.PreparedDataset, tags: list[str]) -> Scores | None:
    """Les scores d'un modèle sur les seuls `tags` ; `None` si aucun post du test historique n'en a."""
    historical = _evaluate_among(suggester, dataset.test, tags)
    if historical is None:
        return None
    return Scores(historical=historical, recent=_evaluate_among(suggester, dataset.recent, tags))


@dataclass(frozen=True)
class _Predecessor:
    """Ce qu'on garde d'un modèle publié une fois évalué : il n'est plus chargé pendant l'entraînement."""

    vocabulary: list[str]
    scores: Scores
    shared_tags: list[str]  # ses tags qui sont aussi dans le dataset
    restricted: Scores | None  # ses scores sur ces seuls tags, `None` s'ils n'apportent rien


def _load_published(directory: Path, artifact_type: str):
    """Le suggesteur publié dans `directory` ; `None` s'il n'y en a pas, ou s'il est d'un autre type."""
    if not directory.exists():
        return None
    try:
        return load_artifact(directory) if read_manifest(directory).type == artifact_type else None
    except ArtifactError as error:
        raise RetrainError(f"le modèle publié de {directory} est inutilisable : {error}") from None


def _evaluate_predecessor(
    model: str, published_dir: Path, dataset: prepare.PreparedDataset
) -> _Predecessor | None:
    published = _load_published(published_dir / model, PUBLISHED_TYPES[model])
    if published is None:
        if model == REFERENCE:
            raise RetrainError(f"{published_dir / model} ne contient pas de modèle publié à comparer")
        return None
    known = set(published.vocabulary)
    shared = [tag for tag in dataset.vocabulary if tag in known]
    informative = shared and known != set(dataset.vocabulary)
    return _Predecessor(
        vocabulary=list(published.vocabulary),
        scores=score(published, dataset),
        shared_tags=shared,
        restricted=score_among(published, dataset, shared) if informative else None,
    )


def _score_restricted(
    predecessor: _Predecessor, candidate: Path, dataset: prepare.PreparedDataset
) -> Restricted | None:
    """L'ancien et le nouveau modèle sur les seuls tags de l'ancien ; `None` si cela n'apporte rien."""
    if predecessor.restricted is None:
        return None
    tags = predecessor.shared_tags
    return Restricted(
        tags=len(tags),
        n_historical=len(data.restrict_to_vocabulary(dataset.test, tags)),
        n_recent=len(data.restrict_to_vocabulary(dataset.recent, tags)),
        old=predecessor.restricted,
        new=score_among(load_artifact(candidate), dataset, tags),
    )


def memory_titles(dataset: prepare.PreparedDataset, count: int = MEMORY_TITLES) -> list[str]:
    """`count` titres du dataset (les plus récents d'abord), répétés si le dataset en a moins."""
    titles = [
        title
        for part in (dataset.recent, dataset.test, dataset.val, dataset.train)
        for title in part["title"].tolist()
    ]
    return list(itertools.islice(itertools.cycle(titles), count))


def retrain_models(
    dataset: prepare.PreparedDataset,
    *,
    models: Sequence[str] = MODELS,
    published_dir: Path,
    candidates_dir: Path,
    checkpoints_dir: Path,
    memory_limits_mb: Mapping[str, float] = acceptance.MEMORY_LIMITS_MB,
    force: bool = False,
    n_jobs: int | None = None,
) -> list[ModelOutcome]:
    """Réentraîne `models`, dans l'ordre de `MODELS`, et juge chacun seul face à son prédécesseur.

    Le modèle publié `m` est lu dans `published_dir/m` ; le modèle classique publié doit toujours y être
    quand `bert` est demandé, car il sert de référence au premier DistilBERT. Le nouvel artefact est écrit
    dans `candidates_dir/m`, jamais dans `lab1/artifacts/`, et les checkpoints dans `checkpoints_dir/m`.
    Un modèle absent de `memory_limits_mb` garde sa limite par défaut. `force` marque (`forced`) les
    seuls modèles refusés.
    """
    if unknown := set(models) - set(MODELS):
        raise ValueError(f"modèles inconnus : {', '.join(sorted(unknown))}")
    requested = [model for model in MODELS if model in models]
    limits = {**acceptance.MEMORY_LIMITS_MB, **memory_limits_mb}

    # Tous d'abord : un modèle publié inutilisable doit échouer avant des heures d'entraînement.
    predecessors = {model: _evaluate_predecessor(model, published_dir, dataset) for model in requested}
    if None in predecessors.values() and REFERENCE not in predecessors:
        predecessors[REFERENCE] = _evaluate_predecessor(REFERENCE, published_dir, dataset)
    reference = None
    if REFERENCE in predecessors:
        reference = Reference(REFERENCE, candidate=False, scores=predecessors[REFERENCE].scores)

    outcomes = []
    for model in requested:
        outcome = _retrain(
            model,
            dataset,
            predecessors[model],
            reference,
            candidate=candidates_dir / model,
            checkpoints=checkpoints_dir / model,
            memory_limit_mb=limits[model],
            force=force,
            n_jobs=n_jobs,
        )
        if model == REFERENCE and outcome.to_publish:
            reference = Reference(REFERENCE, candidate=True, scores=outcome.new)
        outcomes.append(outcome)
    return outcomes


def _retrain(
    model: str,
    dataset: prepare.PreparedDataset,
    predecessor: _Predecessor | None,
    reference: Reference | None,
    *,
    candidate: Path,
    checkpoints: Path,
    memory_limit_mb: float,
    force: bool,
    n_jobs: int | None,
) -> ModelOutcome:
    """Entraîne, évalue, mesure et juge un modèle."""
    label = model_card.LABELS[model]
    print(f"\nréentraînement : {label}")
    try:
        trained = training.train_and_save(
            model,
            dataset,
            candidate,
            seed=dataset.seed,
            data_revision=dataset.revision,
            checkpoints_dir=checkpoints,
            n_jobs=n_jobs,
        )
    except ArtifactError as error:
        raise RetrainError(f"{label} : le nouvel artefact n'a pas pu être écrit : {error}") from error
    new = Scores(historical=trained.historical, recent=trained.recent)

    peak_mb, memory_error = None, None
    try:
        peak_mb = memory.measure_peak_memory(candidate, memory_titles(dataset)).peak_mb
    except memory.MemoryMeasureError as error:
        memory_error = str(error)
    measured = {"memory_mb": peak_mb, "memory_limit_mb": memory_limit_mb, "memory_error": memory_error}

    if predecessor is None:
        decision = acceptance.decide_first(has_recent=new.recent is not None, **measured)
        compared = {"old": None, "reference": reference}
    else:
        old = predecessor.scores
        decision = acceptance.decide(
            old_historical=old.historical["f1_micro"],
            new_historical=new.historical["f1_micro"],
            old_recent=old.recent["f1_micro"] if old.recent else None,
            new_recent=new.recent["f1_micro"] if new.recent else None,
            **measured,
        )
        compared = {
            "old": old,
            "old_vocabulary_size": len(predecessor.vocabulary),
            "lost_tags": tuple(sorted(set(predecessor.vocabulary) - set(dataset.vocabulary))),
            "restricted": _score_restricted(predecessor, candidate, dataset),
        }
    return ModelOutcome(
        model=model,
        candidate_dir=candidate,
        new=new,
        decision=decision,
        memory_mb=peak_mb,
        forced=force and not decision.accepted,
        new_vocabulary_size=len(dataset.vocabulary),
        **compared,
    )


def _comparison_rows(
    old_scores: Scores, new_scores: Scores, columns: tuple[str, str] = ("ancien", "nouveau")
) -> list[tuple[str, ...]]:
    """Les lignes (test, métrique, ancien, nouveau, écart) du tableau, en-tête compris."""
    rows = [("test", "métrique", *columns, "écart")]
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


def _tables(outcome: ModelOutcome) -> list[tuple[str | None, list[tuple[str, ...]]]]:
    """Les tableaux d'un modèle, chacun avec son titre (`None` pour le premier, qui n'en a pas besoin)."""
    if outcome.reference is not None:
        reference, label = outcome.reference, model_card.LABELS[outcome.reference.model]
        which = "réentraîné dans la même exécution" if reference.candidate else "déjà publié"
        columns = (label, model_card.LABELS[outcome.model])
        rows = _comparison_rows(reference.scores, outcome.new, columns)
        return [(f"à titre informatif, face au {label} {which}", rows)]
    tables = [(None, _comparison_rows(outcome.old, outcome.new))]
    if outcome.restricted is not None:
        rows = _comparison_rows(outcome.restricted.old, outcome.restricted.new)
        tables.append((restricted_title(outcome.restricted), rows))
    return tables


def memory_text(outcome: ModelOutcome) -> str:
    return f"{outcome.memory_mb:.0f} Mo" if outcome.memory_mb is not None else "non mesurée"


def verdict_text(outcome: ModelOutcome) -> str:
    """La décision en quelques mots : accepté, premier modèle accepté, refusé, ou refusé mais publié de force.

    Elle reste dans l'historique après le merge : ce qui est à juger au merge, c'est la PR qui le dit.
    """
    if outcome.decision.accepted:
        return "premier modèle, sans prédécesseur" if outcome.is_first else "accepté"
    return "refusé, publié avec --force" if outcome.forced else "refusé"


def vocabulary_text(outcome: ModelOutcome) -> str:
    if outcome.is_first:
        return f"{outcome.new_vocabulary_size} tags (premier modèle, sans prédécesseur)"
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
    """Les tableaux d'un modèle, puis sa décision, en texte."""
    lines = [f"  vocabulaire : {vocabulary_text(outcome)}"]
    for title, rows in _tables(outcome):
        lines += [f"  {title} :"] if title else []
        lines += _text_table(rows)
    lines += [
        f"  mémoire (pic, {MEMORY_TITLES} titres) : {memory_text(outcome)}",
        f"  décision : {verdict_text(outcome)} ({outcome.decision.reason})",
    ]
    return "\n".join(lines)


def _markdown_table(rows: list[tuple[str, ...]]) -> list[str]:
    lines = ["| " + " | ".join(rows[0]) + " |", "|---|---|--:|--:|--:|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows[1:]]


def _capitalized(text: str) -> str:
    return text[0].upper() + text[1:]


def comparison_markdown(outcome: ModelOutcome) -> str:
    """Les mêmes tableaux, en Markdown, sans la décision (`summary_markdown` la dit à part)."""
    lines = [f"Vocabulaire : {vocabulary_text(outcome)}.", ""]
    for title, rows in _tables(outcome):
        lines += [f"{_capitalized(title)} :", ""] if title else []
        lines += [*_markdown_table(rows), ""]
    return "\n".join(lines[:-1])


def summary_markdown(outcomes: Sequence[ModelOutcome]) -> str:
    """Une section par modèle : décision, raison, tableaux et mémoire (corps de la PR, résumé du run)."""
    return "\n\n".join(
        "\n\n".join(
            [
                f"### {_capitalized(model_card.LABELS[outcome.model])}",
                f"**Décision : {verdict_text(outcome)}.** {outcome.decision.reason}",
                comparison_markdown(outcome),
                f"Pic mémoire ({MEMORY_TITLES} titres, processus neuf) : {memory_text(outcome)}.",
            ]
        )
        for outcome in outcomes
    )


def newest_post(dataset: prepare.PreparedDataset) -> str | None:
    """Le jour (`AAAA-MM-JJ`) du post le plus récent du dataset, `None` si aucun post n'est daté."""
    days = [
        date[:10]
        for part in (dataset.train, dataset.val, dataset.test, dataset.recent)
        for date in part["date"]
        if isinstance(date, str) and date
    ]
    return max(days, default=None)


def _scores_record(scores: Scores) -> dict[str, Any]:
    return {"historical_test": scores.historical, "recent_test": scores.recent}


def _restricted_record(restricted: Restricted | None) -> dict[str, Any] | None:
    if restricted is None:
        return None
    return {
        "tags": restricted.tags,
        "n_test": {"historical": restricted.n_historical, "recent": restricted.n_recent},
        "old": _scores_record(restricted.old),
        "new": _scores_record(restricted.new),
    }


def _reference_record(reference: Reference | None) -> dict[str, Any] | None:
    if reference is None:
        return None
    return {
        "model": reference.model,
        "candidate": reference.candidate,
        **_scores_record(reference.scores),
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
        "old": None if outcome.old is None else _scores_record(outcome.old),
        "new": _scores_record(outcome.new),
        "reference": _reference_record(outcome.reference),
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
