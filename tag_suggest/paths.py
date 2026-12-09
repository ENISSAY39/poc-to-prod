"""Chemins par défaut, relatifs à la racine du repo (et non au dossier courant)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LAB1_DIR = REPO_ROOT / "lab1"
DEFAULT_CSV = LAB1_DIR / "stackoverflow_posts.csv"
ARTIFACTS_DIR = LAB1_DIR / "artifacts"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"  # ignoré par Git et jamais déployé (ADR-0008)
