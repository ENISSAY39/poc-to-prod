"""Publier les modèles acceptés et proposer le changement par une PR (ADR-0016), sans la ligne de commande.

Une exécution donne un résultat par modèle réentraîné. Tout ce qui est accepté (ou forcé) part ensemble :
**un seul commit du Hub et une seule PR**. Un modèle refusé à côté d'un modèle accepté est seulement noté
(historique, rapport, fiche, PR) : ses poids ne sont jamais envoyés, et son dossier de la nouvelle
révision est celui de la révision épinglée, même si une PR fermée sans merge a laissé autre chose sur la
tête du repo des poids (`hub.publish_models`). Quand tout est refusé, il n'y a rien à faire ici.

Les étapes, dans l'ordre, et ce qu'un échec laisse derrière lui :

1. **Publier** les poids et la fiche des modèles sur le Hub, en un seul commit. Échec : rien n'a changé,
   ni sur le Hub ni ici ; on relance.
2. **Épingler** dans `models.lock.json` la révision obtenue, et celle du dataset si elle est donnée (deux
   écritures atomiques). Échec de l'une ou de l'autre : le fichier retrouve ses octets d'origine, jamais un
   épinglage sur deux ; la révision publiée reste sans effet (rien ne l'épingle), le message la donne.
3. **Compléter l'historique**, une ligne par modèle en un seul ajout (`published_revision` = la révision
   obtenue, `null` pour un refus). Échec : les épinglages d'origine sont remis, pour ne jamais avoir
   d'épinglage sans sa ligne d'historique.
4. **Regénérer** `docs/historique-modeles.md` d'après l'historique. Échec : les épinglages et l'historique
   sont à jour, le message dit comment le regénérer et finir à la main.
5. **Git** : une nouvelle branche datée, un commit des trois fichiers seuls, un push de cette branche,
   puis la PR. Échec : les fichiers sont à jour (la publication a eu lieu), le message dit où en est Git
   et la commande à lancer pour finir à la main. Rien n'est jamais poussé sur la branche de base.

Si remettre les octets d'origine (2 et 3) échoue aussi, le message le dit, avec la commande qui le fait.

Le merge de la PR déploie, comme pour tout changement de `models.lock.json` ; son revert revient à
l'ancienne révision.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from tag_suggest import gitflow, history, history_report, hub, model_card, pullrequest, retrain

RecordOf = Callable[[retrain.ModelOutcome], dict[str, Any]]


def publish(
    outcomes: Sequence[retrain.ModelOutcome],
    record_of: RecordOf,
    *,
    pin_file: Path,
    history_file: Path,
    dataset_revision: str | None = None,
) -> list[retrain.ModelOutcome]:
    """Publie les modèles à publier, épingle, complète l'historique et le rapport (étapes 1 à 4).

    `record_of(outcome)` est la ligne d'historique d'un résultat ; la fiche en est tirée avant la
    publication (sans la révision, qu'on ne connaît pas encore), la ligne écrite ensuite la contient.
    `dataset_revision` est la révision du Hub du dataset d'entraînement, à épingler avec les poids.
    Renvoie tous les résultats, dans l'ordre, avec `published_revision` sur les seuls modèles publiés.
    """
    to_publish = {outcome.model: outcome.candidate_dir for outcome in outcomes if outcome.to_publish}
    if not to_publish:
        raise ValueError("aucun modèle à publier : tous sont refusés")
    baseline = hub.read_pin(pin_file)
    dataset_repo_id = None
    if dataset_revision is not None:
        dataset_repo_id = hub.read_dataset_pin(pin_file).repo_id
        if dataset_repo_id is None:
            raise retrain.RetrainError(
                f"{pin_file.name} ne nomme pas le repo du dataset (dataset_repo_id) : impossible d'y "
                f"épingler la révision {dataset_revision}. Rien n'a été publié."
            )
    original = pin_file.read_bytes()
    card = model_card.render(
        [*history.read_records(history_file), *(record_of(outcome) for outcome in outcomes)]
    )
    try:
        revision = hub.publish_models(to_publish, card=card, pin_path=pin_file)
    except hub.HubError:
        raise
    except Exception as error:  # le réseau, le Hub, le disque : de toute façon, rien n'a changé ici
        raise retrain.RetrainError(
            f"la publication sur le Hub a échoué : {error}\n"
            "Rien n'a été modifié (ni models.lock.json, ni l'historique, ni Git) : relancez la commande."
        ) from error

    published = [
        replace(outcome, published_revision=revision) if outcome.to_publish else outcome
        for outcome in outcomes
    ]
    try:
        hub.write_pin(hub.Pin(repo_id=baseline.repo_id, revision=revision), pin_file)
        if dataset_revision is not None:
            hub.write_dataset_pin(hub.DatasetPin(dataset_repo_id, dataset_revision), pin_file)
    except (OSError, hub.HubError) as error:
        raise retrain.RetrainError(
            f"les poids sont publiés sur le Hub (révision {revision}) mais {pin_file.name} n'a pas pu être "
            f"mis à jour : {error}\n{_give_back(original, pin_file)} Rien d'autre n'a changé ici : relancez "
            "la commande (nouvelle publication)."
        ) from error
    try:
        history.append_records(history_file, [record_of(outcome) for outcome in published])
    except OSError as error:
        raise retrain.RetrainError(  # pas d'épinglage sans sa ligne d'historique
            f"les poids sont publiés sur le Hub (révision {revision}) mais l'historique n'a pas pu être "
            f"complété : {error}\n{_give_back(original, pin_file)} Relancez la commande (nouvelle "
            "publication)."
        ) from error
    try:
        history_report.write(history_file)
    except OSError as error:
        report = history_report.REPORT_PATH.as_posix()
        raise retrain.RetrainError(
            f"les poids sont publiés sur le Hub (révision {revision}), épinglés dans {pin_file.name} et "
            f"notés dans {history_file.name}, mais {report} n'a pas pu être écrit : {error}\n"
            "Ne relancez pas le réentraînement. Pour finir à la main, regénérez-le :"
            + _commands("uv run python -m tag_suggest.history_report")
            + f"\npuis committez {pin_file.name}, {history_file.name} et {report} sur une nouvelle branche, "
            "poussez-la et ouvrez la PR (`gh pr create`)."
        ) from error
    return published


def _commands(*commands: str) -> str:
    """Des commandes de reprise, une par ligne : PowerShell 5.1 ne connaît pas `&&`."""
    return "".join(f"\n  {command}" for command in commands)


def _give_back(original: bytes, pin_file: Path) -> str:
    """Remet le fichier d'épinglage à ses octets d'origine ; la phrase renvoyée dit ce qu'il en est."""
    try:
        if pin_file.read_bytes() != original:
            hub.restore_pin(original, pin_file)
    except OSError as error:
        return (
            f"Attention, {pin_file.name} n'a pas pu être remis à ses épinglages d'origine ({error}) : "
            f"faites `git restore {pin_file.name}` avant toute autre chose."
        )
    return f"{pin_file.name} a ses épinglages d'origine."


# --- la PR ----------------------------------------------------------------------------------------


def _and(names: Sequence[str]) -> str:
    return " et ".join(names)


def _fate(outcome: retrain.ModelOutcome) -> str:
    """Le sort d'un modèle, dans le titre de la PR."""
    name = model_card.label(outcome.model)
    if not outcome.to_publish:
        return f"{name} refusé"
    if outcome.is_first:
        return f"{name} : premier modèle, " + ("forcé" if outcome.forced else "à juger au merge")
    fate = f"{name} forcé" if outcome.forced else f"{name} accepté"
    if outcome.old.recent is None or outcome.new.recent is None:
        return f"{fate} (sans test récent)"
    before, after = (scores.recent["f1_micro"] for scores in (outcome.old, outcome.new))
    return f"{fate} (F1 micro récent {before:.4f} → {after:.4f})"


def pull_request_title(outcomes: Sequence[retrain.ModelOutcome]) -> str:
    return "Réentraînement : " + ", ".join(_fate(outcome) for outcome in outcomes)


def _first_model_section(outcome: retrain.ModelOutcome, others: Sequence[str]) -> list[str]:
    """Ce que le relecteur doit savoir d'un premier modèle : c'est lui qui décide."""
    name = model_card.label(outcome.model)
    whole = ""
    if others:
        names = _and([model_card.label(other) for other in others])
        whole = (
            f" La PR se merge en entier : la fermer écarte aussi le {names}. Pour ne garder que le {names}, "
            f"fermez-la et relancez avec `--models {' '.join(others)}`."
        )
    return [
        f"## À décider : premier {name}",
        "",
        f"La révision des poids épinglée jusqu'ici ne contient pas de {name} : il n'a pas de prédécesseur, "
        "donc aucun seuil de F1 ne lui a été appliqué (seulement la limite mémoire et l'exigence d'un test "
        "récent). Son tableau, face au modèle classique, est informatif : **c'est à vous de décider, en "
        f"mergeant ou non cette PR**.{whole}",
        "",
        "Le merge met ses poids dans la révision déployée, mais ne change pas les modèles servis en ligne : "
        "ce sont ceux de `TAG_SUGGEST_MODELS`, un réglage du service Render (voir `render.yaml`) que cette "
        "PR ne touche pas.",
        "",
    ]


def pull_request_body(
    outcomes: Sequence[retrain.ModelOutcome],
    records: Sequence[dict[str, Any]],
    repo_id: str,
    dataset_revision: str | None = None,
) -> str:
    """Le corps de la PR (Markdown, en français) : les tableaux, les décisions, ce que la PR change."""
    published = [outcome.model for outcome in outcomes if outcome.to_publish]
    untouched = [f"`{model}/`" for model in model_card.LABELS if model not in published]
    revision = _published_revision(outcomes)
    record = records[0]  # la date, les données et la baseline sont les mêmes pour toute l'exécution
    data = record["data"]

    lines = ["## Résultat", "", retrain.summary_markdown(outcomes), ""]
    for outcome in outcomes:
        name = model_card.label(outcome.model)
        if outcome.forced:
            lines += [
                f"> Le seuil d'acceptation a refusé le {name} ; il est publié avec `--force` (noté "
                "`forced: true` dans l'historique).",
                "",
            ]
        if outcome.to_publish and outcome.is_first:
            lines += _first_model_section(outcome, [model for model in published if model != outcome.model])
    lines += [
        "## Ce que change cette PR",
        "",
        f"- `models.lock.json` : révision des poids `{record['baseline_revision']}` → `{revision}` (repo "
        f"`{repo_id}`).",
        *(
            [f"- `models.lock.json` : révision du dataset épinglée à `{dataset_revision}`."]
            if dataset_revision is not None
            else []
        ),
        f"- Sur le Hub, {_and([f'`{model}/`' for model in published])} "
        + ("est remplacé" if len(published) == 1 else "sont remplacés")
        + (f" ; {_and(untouched)} reste celui de l'ancienne révision" if untouched else "")
        + ". La fiche des modèles est déjà à jour (même commit que les poids).",
        *(
            f"- Aucun poids n'est publié pour le {model_card.label(outcome.model)}, refusé : son refus est "
            "seulement noté."
            for outcome in outcomes
            if not outcome.to_publish
        ),
        "- `metrics-history.jsonl` : "
        + ("une ligne ajoutée." if len(records) == 1 else f"{len(records)} lignes ajoutées, une par modèle."),
        f"- `{history_report.REPORT_PATH.as_posix()}` : regénéré d'après l'historique.",
        f"- Données : `{data['revision']}` (posts les plus récents du "
        f"{data.get('newest_post') or 'non daté'}), test historique de {record['n_test']['historical']} "
        f"posts, test récent de {record['n_test']['recent']}.",
        "",
        "## Merge et retour arrière",
        "",
        "Le merge sur `main` lance la CI puis le workflow Deploy, comme pour tout changement de "
        "`models.lock.json` : l'image est reconstruite avec la nouvelle révision des poids, puis déployée.",
        "",
        "Pour revenir en arrière, faites un revert de cette PR : l'ancienne révision est de nouveau "
        "épinglée et redéployée. Les anciens poids restent sur le Hub.",
    ]
    return "\n".join(lines) + "\n"


def _published_revision(outcomes: Sequence[retrain.ModelOutcome]) -> str:
    """La révision du Hub, la même pour tous les modèles publiés."""
    return next(outcome.published_revision for outcome in outcomes if outcome.to_publish)


# --- Git ------------------------------------------------------------------------------------------

ENGLISH_LABELS = {"classic": "classic model", "bert": "DistilBERT"}  # le message de commit est en anglais


def _english_verdict(outcome: retrain.ModelOutcome) -> str:
    if outcome.forced:
        return "refused, published with --force"
    if not outcome.to_publish:
        return "refused, not published"
    return "first model, to be judged at merge" if outcome.is_first else "accepted"


def commit_message(
    outcomes: Sequence[retrain.ModelOutcome],
    records: Sequence[dict[str, Any]],
    dataset_revision: str | None = None,
) -> str:
    published = [outcome for outcome in outcomes if outcome.to_publish]
    action = "Force-publish" if all(outcome.forced for outcome in published) else "Publish"
    names = " and ".join(ENGLISH_LABELS[outcome.model] for outcome in published)
    record = records[0]
    lines = [f"{action} the retrained {names}: pin weights {_published_revision(outcomes)[:8]}", ""]
    for outcome in outcomes:
        name = ENGLISH_LABELS[outcome.model]
        lines.append(f"{name[0].upper()}{name[1:]}: {_english_verdict(outcome)} ({outcome.decision.reason})")
    lines.append(f"Data: {record['data']['revision']}")
    if dataset_revision is not None:
        lines.append(f"Dataset revision: {dataset_revision}")
    lines.append(f"Previous weights revision: {record['baseline_revision']}")
    return "\n".join(lines) + "\n"


def propose(
    outcomes: Sequence[retrain.ModelOutcome],
    records: Sequence[dict[str, Any]],
    checkout: gitflow.Checkout,
    *,
    base: str,
    repo_id: str,
    now: datetime,
    dataset_revision: str | None = None,
) -> tuple[str, str]:
    """Commit, push et PR (étape 5) des résultats de `publish` ; renvoie la branche et l'adresse de la PR."""
    branch = f"retrain/{now:%Y%m%d-%H%M%S}"
    done = (
        f"les poids sont publiés sur le Hub (révision {_published_revision(outcomes)}), épinglés dans "
        "models.lock.json et notés dans metrics-history.jsonl"
    )
    files = " ".join(checkout.paths)

    try:
        checkout.commit_on_new_branch(branch, commit_message(outcomes, records, dataset_revision))
    except gitflow.GitError as error:
        # Un commit refusé (identité, hook) laisse la branche créée : la recréer échouerait.
        switch = [] if _is_on(checkout, branch) else [f"git switch -c {branch}"]
        raise retrain.RetrainError(
            f"{done}, mais le commit a échoué : {error}\n"
            "Ces fichiers sont modifiés dans le dépôt (voir `git status`). Pour finir à la main, lancez dans "
            "l'ordre :"
            + _commands(
                *switch,
                f"git add -- {files}",
                # `-- fichiers` : seulement eux, pas ce que vous auriez mis dans l'index.
                f'git commit -m "Retrain the models" -- {files}',
                f"git push -u origin {branch}",
                f"gh pr create --base {base} --head {branch}",
            )
        ) from error
    try:
        checkout.push(branch)
    except gitflow.GitError as error:
        raise retrain.RetrainError(
            f"{done}, mais le push a échoué : {error}\n"
            f"Le commit est fait sur la branche {branch}, sur laquelle vous êtes. Pour finir, lancez dans "
            "l'ordre :"
            + _commands(f"git push -u origin {branch}", f"gh pr create --base {base} --head {branch}")
        ) from error
    try:
        url = pullrequest.open_pull_request(
            checkout.top,
            base=base,
            head=branch,
            title=pull_request_title(outcomes),
            body=pull_request_body(outcomes, records, repo_id, dataset_revision),
        )
    except pullrequest.PullRequestError as error:
        raise retrain.RetrainError(
            f"{done}, mais la PR n'a pas pu être ouverte : {error}\n"
            f"La branche {branch} est poussée : ouvrez la PR sur GitHub, ou lancez :"
            + _commands(f"gh pr create --base {base} --head {branch}")
        ) from error
    return branch, url


def _is_on(checkout: gitflow.Checkout, branch: str) -> bool:
    try:
        return gitflow.git(checkout.top, "branch", "--show-current").strip() == branch
    except gitflow.GitError:
        return False
