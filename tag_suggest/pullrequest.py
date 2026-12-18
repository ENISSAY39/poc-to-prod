"""Ouvrir une pull request avec la CLI GitHub (`gh`), seul module qui l'appelle (ADR-0016).

`gh` est le programme de l'utilisateur, déjà connecté à GitHub (`gh auth login`) : ni token ni clé
n'entrent dans le code. `run_gh` est la seule frontière avec le sous-processus ; les tests la remplacent.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path


class PullRequestError(Exception):
    """`gh` n'est pas utilisable ou a refusé de créer la PR ; le message dit pourquoi."""


def run_gh(args: Sequence[str], *, cwd: str | Path, stdin: str | None = None) -> str:
    """Lance `gh args` dans `cwd`, `stdin` (UTF-8) sur son entrée ; renvoie sa sortie standard."""
    try:
        result = subprocess.run(
            ["gh", *args],
            cwd=cwd,
            input=None if stdin is None else stdin.encode("utf-8"),
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        raise PullRequestError(
            "gh (la CLI GitHub) est introuvable : installez-la (https://cli.github.com) puis connectez-vous "
            "(gh auth login)"
        ) from None
    stdout = result.stdout.decode("utf-8", errors="replace")
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip() or stdout.strip()
        raise PullRequestError(f"gh {' '.join(args[:2])} a échoué : {detail}")
    return stdout


def require_gh(directory: str | Path) -> None:
    """Échoue tout de suite si `gh` n'est pas installé : mieux vaut le savoir avant d'entraîner."""
    run_gh(["--version"], cwd=directory)


def open_pull_request(directory: str | Path, *, base: str, head: str, title: str, body: str) -> str:
    """Ouvre une PR de la branche `head` (déjà poussée) vers `base` ; renvoie son adresse."""
    output = run_gh(
        ["pr", "create", "--base", base, "--head", head, "--title", title, "--body-file", "-"],
        cwd=directory,
        stdin=body,  # entrée standard : pas de fichier temporaire, ni de limite de taille d'argument
    )
    lines = output.strip().splitlines()
    return lines[-1].strip() if lines else ""
