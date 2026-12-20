"""Publier le modèle accepté et proposer le changement par une PR (ADR-0016), sans la ligne de commande.

Les étapes, dans l'ordre, et ce qu'un échec laisse derrière lui :

1. **Publier** les poids et la fiche du modèle sur le Hub, en un seul commit. Échec : rien n'a changé,
   ni sur le Hub ni ici ; on relance.
2. **Épingler** la révision obtenue dans `models.lock.json` (écriture atomique). Échec : le fichier est
   intact, la révision publiée reste sans effet (rien ne l'épingle) ; le message la donne.
3. **Compléter l'historique** (`published_revision` = la révision obtenue). Échec : l'ancien épinglage est
   remis, pour ne jamais avoir d'épinglage sans sa ligne d'historique.
4. **Regénérer** `docs/historique-modeles.md` d'après l'historique. Échec : l'épinglage et l'historique
   sont à jour, le message dit comment le regénérer et finir à la main.
5. **Git** : une nouvelle branche datée, un commit des trois fichiers seuls, un push de cette branche,
   puis la PR. Échec : les fichiers sont à jour (la publication a eu lieu), le message dit où en est Git
   et la commande à lancer pour finir à la main. Rien n'est jamais poussé sur la branche de base.

Le merge de la PR déploie, comme pour tout changement de `models.lock.json` ; son revert revient à
l'ancienne révision.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from tag_suggest import gitflow, history, history_report, hub, model_card, pullrequest, retrain

RecordOf = Callable[[retrain.ModelOutcome], dict[str, Any]]


def publish(
    outcome: retrain.ModelOutcome,
    record_of: RecordOf,
    *,
    pin_file: Path,
    history_file: Path,
) -> retrain.ModelOutcome:
    """Publie le modèle de `outcome`, épingle sa révision, complète l'historique et le rapport (1 à 4).

    `record_of(outcome)` est la ligne d'historique d'un résultat ; la fiche en est tirée avant la
    publication (sans la révision, qu'on ne connaît pas encore), la ligne écrite ensuite la contient.
    Renvoie `outcome` avec sa `published_revision`.
    """
    baseline = hub.read_pin(pin_file)
    original = pin_file.read_bytes()
    card = model_card.render([*history.read_records(history_file), record_of(outcome)])
    try:
        revision = hub.publish_models({outcome.model: outcome.candidate_dir}, card=card, pin_path=pin_file)
    except hub.HubError:
        raise
    except Exception as error:  # le réseau, le Hub, le disque : de toute façon, rien n'a changé ici
        raise retrain.RetrainError(
            f"la publication sur le Hub a échoué : {error}\n"
            "Rien n'a été modifié (ni models.lock.json, ni l'historique, ni Git) : relancez la commande."
        ) from error

    published = replace(outcome, published_revision=revision)
    try:
        hub.write_pin(hub.Pin(repo_id=baseline.repo_id, revision=revision), pin_file)
    except OSError as error:
        raise retrain.RetrainError(
            f"les poids sont publiés sur le Hub (révision {revision}) mais {pin_file.name} n'a pas pu être "
            f"mis à jour : {error}\nLe fichier est intact et rien d'autre n'a changé : mettez cette révision "
            f"dans `revision` de {pin_file.name} à la main, ou relancez la commande (nouvelle publication)."
        ) from error
    try:
        history.append_records(history_file, [record_of(published)])
    except OSError as error:
        with contextlib.suppress(OSError):
            hub.restore_pin(original, pin_file)  # pas d'épinglage sans sa ligne d'historique
        raise retrain.RetrainError(
            f"les poids sont publiés sur le Hub (révision {revision}) mais l'historique n'a pas pu être "
            f"complété : {error}\n{pin_file.name} a retrouvé son ancienne révision, rien d'autre n'a "
            "changé : relancez la commande, ou épinglez cette révision à la main."
        ) from error
    try:
        history_report.write(history_file)
    except OSError as error:
        report = history_report.REPORT_PATH.as_posix()
        raise retrain.RetrainError(
            f"les poids sont publiés sur le Hub (révision {revision}), épinglés dans {pin_file.name} et "
            f"notés dans {history_file.name}, mais {report} n'a pas pu être écrit : {error}\n"
            "Ne relancez pas le réentraînement. Pour finir à la main : `uv run python -m "
            f"tag_suggest.history_report`, puis committez {pin_file.name}, {history_file.name} et {report} "
            "sur une nouvelle branche, poussez-la et ouvrez la PR (`gh pr create`)."
        ) from error
    return published


def pull_request_title(outcome: retrain.ModelOutcome) -> str:
    forced = " (forcé)" if outcome.forced else ""
    if outcome.old.recent is None or outcome.new.recent is None:
        return f"Réentraînement du modèle classique{forced} : sans test récent"
    return (
        f"Réentraînement du modèle classique{forced} : F1 micro récent "
        f"{outcome.old.recent['f1_micro']:.4f} → {outcome.new.recent['f1_micro']:.4f}"
    )


def pull_request_body(outcome: retrain.ModelOutcome, record: dict[str, Any], repo_id: str) -> str:
    """Le corps de la PR (Markdown, en français) : le tableau, la décision, ce que la PR change."""
    data = record["data"]
    forced_note = (
        [
            "> Le seuil d'acceptation a refusé ce modèle ; il est publié avec `--force` (noté `forced: true` "
            "dans l'historique).",
            "",
        ]
        if outcome.forced
        else []
    )
    lines = [
        "## Réentraînement du modèle classique",
        "",
        f"**Décision : {retrain.verdict_text(outcome)}.** {outcome.decision.reason}",
        "",
        *forced_note,
        retrain.comparison_markdown(outcome),
        "",
        f"Pic mémoire (1 000 titres, processus neuf) : {retrain.memory_text(outcome)}.",
        "",
        "## Ce que change cette PR",
        "",
        f"- `models.lock.json` : révision des poids `{record['baseline_revision']}` → "
        f"`{outcome.published_revision}` (repo `{repo_id}`). Le BERT publié est inchangé dans cette "
        "révision.",
        "- `metrics-history.jsonl` : une ligne ajoutée.",
        f"- `{history_report.REPORT_PATH.as_posix()}` : regénéré d'après l'historique.",
        f"- Données : `{data['revision']}` (posts les plus récents du "
        f"{data.get('newest_post') or 'non daté'}), test historique de {record['n_test']['historical']} "
        f"posts, test récent de {record['n_test']['recent']}.",
        "- La fiche du modèle sur le Hub est déjà mise à jour (même commit que les poids).",
        "",
        "## Merge et retour arrière",
        "",
        "Le merge sur `main` lance la CI puis le workflow Deploy, comme pour tout changement de "
        "`models.lock.json` : le service télécharge la nouvelle révision des poids.",
        "",
        "Pour revenir en arrière, faites un revert de cette PR : l'ancienne révision est de nouveau "
        "épinglée et redéployée. Les anciens poids restent sur le Hub.",
    ]
    return "\n".join(lines) + "\n"


def commit_message(outcome: retrain.ModelOutcome, record: dict[str, Any]) -> str:
    action = "Force-publish" if outcome.forced else "Publish"
    return (
        f"{action} the retrained classic model: pin weights revision {outcome.published_revision[:8]}\n\n"
        f"Decision: {retrain.verdict_text(outcome)} ({outcome.decision.reason})\n"
        f"Data: {record['data']['revision']}\n"
        f"Previous weights revision: {record['baseline_revision']}\n"
    )


def propose(
    outcome: retrain.ModelOutcome,
    record: dict[str, Any],
    checkout: gitflow.Checkout,
    *,
    base: str,
    repo_id: str,
    now: datetime,
) -> tuple[str, str]:
    """Commit, push et PR (étape 5) ; renvoie la branche et l'adresse de la PR."""
    branch = f"retrain/{outcome.model}-{now:%Y%m%d-%H%M%S}"
    done = (
        f"les poids sont publiés sur le Hub (révision {outcome.published_revision}), épinglés dans "
        f"models.lock.json et notés dans metrics-history.jsonl"
    )
    files = " ".join(checkout.paths)

    try:
        checkout.commit_on_new_branch(branch, commit_message(outcome, record))
    except gitflow.GitError as error:
        raise retrain.RetrainError(
            f"{done}, mais le commit a échoué : {error}\n"
            f"Ces fichiers sont modifiés dans le dépôt (voir `git status`). Pour finir à la main : "
            f'git switch -c {branch} && git add {files} && git commit -m "Retrain the classic model" && '
            f"git push -u origin {branch} && gh pr create --base {base} --head {branch}"
        ) from error
    try:
        checkout.push(branch)
    except gitflow.GitError as error:
        raise retrain.RetrainError(
            f"{done}, mais le push a échoué : {error}\n"
            f"Le commit est fait sur la branche {branch}, sur laquelle vous êtes. Pour finir : "
            f"git push -u origin {branch} && gh pr create --base {base} --head {branch}"
        ) from error
    try:
        url = pullrequest.open_pull_request(
            checkout.top,
            base=base,
            head=branch,
            title=pull_request_title(outcome),
            body=pull_request_body(outcome, record, repo_id),
        )
    except pullrequest.PullRequestError as error:
        raise retrain.RetrainError(
            f"{done}, mais la PR n'a pas pu être ouverte : {error}\n"
            f"La branche {branch} est poussée : ouvrez la PR sur GitHub, ou lancez "
            f"gh pr create --base {base} --head {branch}"
        ) from error
    return branch, url
