"""Committer les fichiers d'un réentraînement sur une nouvelle branche et la pousser (ADR-0016).

Le vrai `git`, lancé dans le dépôt qui contient les fichiers à committer. Le garde-fou sert avant tout
entraînement : la commande ne doit committer **que** ses fichiers, donc ils ne doivent pas avoir de
modification à eux, et le départ se fait de la branche de base (la PR vise cette branche). Le commit
ne prend que ces fichiers (`git commit -- chemins`) : ce que l'utilisateur a modifié ou mis dans
l'index d'autre reste où il est. Rien n'est jamais poussé sur la branche de base.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


class GitError(Exception):
    """Git n'est pas utilisable ou a refusé une commande ; le message dit pourquoi."""


def git(directory: str | Path, *args: str, stdin: str | None = None) -> str:
    """Lance `git args` dans `directory` ; renvoie sa sortie standard."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=directory,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError:
        raise GitError("git est introuvable") from None
    if result.returncode != 0:
        raise GitError(f"git {args[0]} a échoué : {(result.stderr or result.stdout).strip()}")
    return result.stdout


@dataclass(frozen=True)
class Checkout:
    """Le dépôt (sa racine) et les fichiers de la commande, en chemins relatifs à cette racine."""

    top: Path
    paths: tuple[str, ...]

    def commit_on_new_branch(self, branch: str, message: str) -> None:
        """Crée `branch` à partir de la branche courante et y committe les seuls fichiers de la commande."""
        git(self.top, "switch", "-c", branch)
        git(self.top, "add", "--", *self.paths)
        git(self.top, "commit", "-F", "-", "--", *self.paths, stdin=message)

    def push(self, branch: str, remote: str = "origin") -> None:
        git(self.top, "push", "-u", remote, branch)


def require_identity(directory: str | Path) -> None:
    """Échoue si Git n'a pas de nom ou d'e-mail à mettre dans un commit : mieux vaut le savoir avant
    d'entraîner. `git var` applique les mêmes règles que `git commit`, et ne change rien."""
    for variable in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
        try:
            git(directory, "var", variable)
        except GitError as error:
            reason = str(error).splitlines()[-1]  # avant, Git donne ses propres conseils
            raise GitError(
                f"Git n'a pas d'identité pour committer ({reason}). Donnez-la-lui, puis relancez :\n"
                '  git config user.name "Votre nom"\n  git config user.email "vous@example.com"'
            ) from None


def require_clean(files: Sequence[str | Path], base: str) -> Checkout:
    """Le dépôt des `files`, s'il est sur `base` et qu'aucun de ces fichiers n'a de modification.

    Échoue sinon, avec un message qui dit quoi faire. Un fichier qui n'existe pas encore et n'est pas
    suivi (l'historique avant le premier réentraînement) est « propre ».
    """
    files = [Path(file) for file in files]
    directory = files[0].parent
    if not directory.is_dir():
        raise GitError(f"{directory} n'existe pas")
    try:
        top = Path(git(directory, "rev-parse", "--show-toplevel").strip())
    except GitError:
        raise GitError(
            f"{directory} n'est pas dans un dépôt Git : la commande committe ses fichiers sur une nouvelle "
            "branche. Pour un essai sans rien publier, ajoutez --no-publish"
        ) from None
    paths = []
    for file in files:
        try:
            paths.append(file.resolve().relative_to(top.resolve()).as_posix())
        except ValueError:
            raise GitError(f"{file} n'est pas dans le dépôt Git {top} des autres fichiers") from None

    current = git(top, "branch", "--show-current").strip()
    if current != base:
        raise GitError(
            f"vous êtes sur {current or 'un HEAD détaché'}, pas sur {base} : la PR vise {base} et la branche "
            f"du réentraînement part de la branche courante. Faites `git switch {base}`, ou choisissez la "
            "branche visée avec --base"
        )
    modified = [
        line
        for line in git(top, "status", "--porcelain", "--untracked-files=all", "--", *paths).split("\n")
        if line
    ]
    if modified:
        raise GitError(
            "des fichiers que la commande committe ont des modifications non committées :\n  "
            + "\n  ".join(modified)
            + "\ncommittez-les (par exemple ce qu'a laissé une publication interrompue) ou annulez-les "
            "(git restore), puis relancez : la commande ne committe que ses fichiers, sans les vôtres"
        )
    return Checkout(top=top, paths=tuple(paths))
