"""Checkpoints d'entraînement de BERT. Voir docs/adr/0008-checkpoints-bert-distincts-des-artefacts.md.

Un checkpoint sert à reprendre un entraînement, jamais à suggérer des tags (glossaire) : le
dossier des checkpoints est ignoré par Git et n'est pas déployé. Il contient deux fichiers.

- `last.pt` : l'état complet à la fin de la dernière epoch (poids, optimiseur, scheduler, epoch,
  états aléatoires, historique de validation, configuration) ;
- `best.pt` : les poids seuls de l'epoch au meilleur F1 micro de validation.

Les fichiers sont écrits dans un fichier temporaire, puis remplacés : un plantage pendant l'écriture
laisse le checkpoint précédent intact.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

LAST_FILE = "last.pt"
BEST_FILE = "best.pt"


class CheckpointError(Exception):
    """Le checkpoint ne permet pas de reprendre l'entraînement demandé."""


def _atomic_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with open(temporary, "wb") as file:
            torch.save(obj, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)  # atomique : on a l'ancien fichier ou le nouveau, jamais un mélange
    finally:
        temporary.unlink(missing_ok=True)


def capture_random_states(loader_generator: torch.Generator) -> dict[str, Any]:
    """Les états des générateurs aléatoires dont dépend l'entraînement."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader": loader_generator.get_state(),
    }


def restore_random_states(states: dict[str, Any], loader_generator: torch.Generator) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if states["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])
    loader_generator.set_state(states["loader"])


def describe_differences(saved: dict[str, Any], requested: dict[str, Any]) -> list[str]:
    """Les écarts entre la configuration d'un checkpoint et celle de l'entraînement demandé."""
    differences = []
    for key in sorted(saved.keys() | requested.keys()):
        before, now = saved.get(key), requested.get(key)
        if before == now:
            continue
        if key == "vocabulary":
            differences.append(f"vocabulaire : {len(before)} tags dans le checkpoint, {len(now)} demandés")
        elif key == "data":
            differences.append("données : les titres ou tags d'entraînement ou de validation ont changé")
        else:
            differences.append(f"{key} : {before!r} dans le checkpoint, {now!r} demandé")
    return differences


class CheckpointStore:
    """Le dossier des checkpoints d'un entraînement."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    @property
    def last_path(self) -> Path:
        return self.directory / LAST_FILE

    @property
    def best_path(self) -> Path:
        return self.directory / BEST_FILE

    def has_last(self) -> bool:
        return self.last_path.exists()

    def clear(self) -> None:
        """Oublie les checkpoints d'un entraînement précédent."""
        for path in (self.last_path, self.best_path):
            path.unlink(missing_ok=True)

    def save_last(self, state: dict[str, Any]) -> None:
        _atomic_save(state, self.last_path)

    def save_best(self, weights: dict[str, torch.Tensor]) -> None:
        _atomic_save(weights, self.best_path)

    def load_last(self, requested_config: dict[str, Any]) -> dict[str, Any]:
        """Lit le dernier checkpoint ; refuse s'il a été écrit avec une autre configuration."""
        # Le fichier contient des états aléatoires (tuples, tableaux numpy) : weights_only=False.
        # Il est écrit par cet entraînement, jamais téléchargé.
        state = torch.load(self.last_path, map_location="cpu", weights_only=False)
        differences = describe_differences(state["config"], requested_config)
        if differences:
            listing = "\n".join(f"  - {line}" for line in differences)
            raise CheckpointError(
                f"Reprise impossible : la configuration diffère de celle du checkpoint {self.last_path}\n"
                f"{listing}\n"
                "Relancez avec la configuration d'origine, ou sans reprise pour recommencer "
                "(les checkpoints existants seront alors écrasés)."
            )
        return state

    def load_best(self) -> dict[str, torch.Tensor]:
        return torch.load(self.best_path, map_location="cpu", weights_only=True)
