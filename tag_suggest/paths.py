"""Chemins par défaut, relatifs à la racine du repo (et non au dossier courant)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LAB1_DIR = REPO_ROOT / "lab1"
DEFAULT_CSV = LAB1_DIR / "stackoverflow_posts.csv"
ARTIFACTS_DIR = LAB1_DIR / "artifacts"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"  # ignoré par Git et jamais déployé (ADR-0008)
DATA_DIR = REPO_ROOT / "data"  # données préparées, hors Git (ADR-0016)
DATASET_DIR = DATA_DIR / "dataset"
RETRAIN_DIR = DATA_DIR / "retrain"  # modèles publiés téléchargés et nouveaux artefacts du réentraînement
STACKEXCHANGE_DIR = DATA_DIR / "stackexchange"  # cache de la collecte par l'API Stack Exchange
# Test récent figé : hors de `dataset/`, pour survivre à une nouvelle préparation. « all_tags » : tiré
# parmi tous les posts récents (ADR-0017) ; l'ancien `recent_test.jsonl`, tiré parmi les seuls posts des
# 50 tags, n'est plus lu.
RECENT_TEST_FILE = DATA_DIR / "recent_test_all_tags.jsonl"
TEACHER_CSV = REPO_ROOT / "data-prof" / "stackoverflow_questions.csv"  # hors Git : fichier de l'enseignant
# Historique des métriques de chaque réentraînement, versionné (ADR-0016) : donc ni sous data/ ni sous lab1/.
HISTORY_FILE = REPO_ROOT / "metrics-history.jsonl"
