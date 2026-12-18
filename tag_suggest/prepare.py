"""Préparation du dataset de réentraînement (ADR-0016) : sources -> format commun -> dataset.

Ce module ne dépend d'aucun modèle (ni torch ni scikit-learn) : il lit les sources, les ramène
à un format commun, dédoublonne, restreint au vocabulaire, retire le test historique du reste
et découpe en entraînement et validation.

Format commun : un post par ligne, colonnes `post_id` (entier), `date` (ISO 8601 ou absente),
`title`, `tags` (liste) et `source` (`lab1`, `teacher`, plus tard l'API Stack Exchange).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tag_suggest import data

COLUMNS = ["post_id", "date", "title", "tags", "source"]

# Un dataset préparé est un dossier : une partie par fichier JSON Lines (un post par ligne) et un
# `dataset.json` qui décrit l'ensemble. Le test récent (API) s'y ajoutera sans changer le format.
PART_FILES = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test_historical.jsonl"}
MANIFEST_FILE = "dataset.json"
FORMAT_VERSION = 1


DEFAULT_VAL_FRACTION = 0.1  # part de la validation dans ce qui reste une fois le test historique retiré


class PrepareError(Exception):
    """Les données ne permettent pas de préparer le dataset ; le message dit quoi corriger."""


@dataclass
class PreparedDataset(data.Dataset):
    """Un `data.Dataset` dont `test` est le test historique figé, avec sa provenance.

    `seed` est la graine du découpage entraînement / validation. `report` compte ce que la
    préparation a lu et écarté (aucun contenu de post).
    """

    seed: int
    report: dict
    revision: str  # empreinte du contenu (`sha256:...`), notée dans le manifeste des artefacts


def normalize_title(title: str) -> str:
    """Forme de comparaison d'un titre : sans différence de casse, d'espaces ni de forme Unicode."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", title).casefold()).strip()


def stable_id(title: str) -> int:
    """Identifiant d'un post sans identifiant, dérivé de son titre normalisé.

    Toujours strictement négatif : un `post_id` Stack Overflow est un entier positif, donc
    aucune collision possible. Il ne dépend ni de l'ordre des lignes ni du fichier lu.
    """
    digest = hashlib.sha256(normalize_title(title).encode("utf-8")).digest()
    return -(int.from_bytes(digest[:8], "big") >> 1) - 1


def read_lab1_csv(path: str | Path = data.DEFAULT_CSV) -> pd.DataFrame:
    """Lit le CSV du lab 1 (format long, `post_id` Stack Overflow) dans le format commun."""
    posts = data.load_posts(path)
    return pd.DataFrame(
        {
            "post_id": posts["post_id"].astype("int64"),
            "date": None,
            "title": posts["title"],
            "tags": posts["tags"],
            "source": "lab1",
        },
        columns=COLUMNS,
    )


def read_teacher_csv(path: str | Path) -> pd.DataFrame:
    """Lit le fichier de l'enseignant (large, séparateur `;`, BOM, sans identifiant).

    Une colonne `question` (le titre) puis une colonne par tag, vides quand le post a moins de
    tags. `keep_default_na=False` : le tag `null` existe.
    """
    raw = pd.read_csv(path, sep=";", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    if "question" not in raw.columns or len(raw.columns) < 2:
        raise PrepareError(
            f"{path} : colonnes attendues : question puis une colonne par tag, séparées par « ; » "
            f"(trouvé : {', '.join(raw.columns)})"
        )
    titles = [title.strip() for title in raw["question"]]
    tag_columns = [column for column in raw.columns if column != "question"]
    tags = [
        list(dict.fromkeys(tag.strip() for tag in row if tag.strip()))
        for row in raw[tag_columns].itertuples(index=False)
    ]
    return pd.DataFrame(
        {
            "post_id": [stable_id(title) for title in titles],
            "date": None,
            "title": titles,
            "tags": tags,
            "source": "teacher",
        },
        columns=COLUMNS,
    )


def prepare_dataset(
    posts: pd.DataFrame,
    vocabulary: Sequence[str],
    historical_test_ids: Collection[int],
    seed: int = data.DEFAULT_SEED,
    val_fraction: float = DEFAULT_VAL_FRACTION,
) -> PreparedDataset:
    """Prépare le dataset à partir de posts au format commun (toutes sources concaténées).

    Les tags hors vocabulaire sont retirés et les posts qui n'en gardent aucun sont exclus. Le
    test historique est formé exactement des posts de `historical_test_ids`. Le reste est
    dédoublonné (par identifiant, puis par titre normalisé, le premier gagne ; un post qui
    reprend l'identifiant ou le titre d'un post du test historique est retiré) puis découpé en
    entraînement et validation, de façon reproductible à graine fixée.
    """
    vocabulary = list(vocabulary)
    restricted = data.restrict_to_vocabulary(posts, vocabulary)

    wanted = {int(post_id) for post_id in historical_test_ids}
    in_test = restricted["post_id"].isin(wanted)
    test = restricted[in_test].drop_duplicates("post_id").sort_values("post_id").reset_index(drop=True)
    missing = wanted - set(test["post_id"])
    if missing:
        raise PrepareError(
            f"{len(missing)} post(s) du test historique sont introuvables parmi les sources "
            f"(ou sans tag du vocabulaire), par exemple {sorted(missing)[:5]}"
        )

    rest = restricted[~in_test]
    n_rest = len(rest)
    titles = rest["title"].map(normalize_title)
    test_titles = set(test["title"].map(normalize_title))
    keep = ~rest["post_id"].duplicated() & ~titles.duplicated() & ~titles.isin(test_titles)
    rest = rest[keep].sort_values("post_id").reset_index(drop=True)

    order = np.random.default_rng(seed).permutation(len(rest))
    n_val = int(len(rest) * val_fraction)
    val = rest.iloc[order[:n_val]].reset_index(drop=True)
    train = rest.iloc[order[n_val:]].reset_index(drop=True)

    parts = {"train": train, "val": val, "test": test}
    return PreparedDataset(
        **parts,
        vocabulary=vocabulary,
        coverage=len(restricted) / len(posts) if len(posts) else 0.0,
        seed=seed,
        report={
            "read": len(posts),
            "without_vocabulary_tag": len(posts) - len(restricted),
            "duplicates": n_rest - len(rest),
        },
        revision=_revision({name: _serialize(part) for name, part in parts.items()}, vocabulary),
    )


def _serialize(posts: pd.DataFrame) -> bytes:
    """Un post par ligne en JSON, toujours les mêmes octets pour les mêmes posts (fin de ligne `\n`)."""
    lines = []
    for post in posts.to_dict("records"):
        record = {
            "post_id": int(post["post_id"]),
            "date": post["date"] if isinstance(post["date"], str) else None,
            "title": post["title"],
            "tags": list(post["tags"]),
            "source": post["source"],
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    return "".join(f"{line}\n" for line in lines).encode("utf-8")


def _revision(serialized: dict[str, bytes], vocabulary: Sequence[str]) -> str:
    """Empreinte des fichiers de chaque partie et du vocabulaire (pas du reste de `dataset.json`)."""
    digest = hashlib.sha256()
    for name in PART_FILES:
        digest.update(f"{name}\0".encode())
        digest.update(serialized[name])
        digest.update(b"\0")
    digest.update(json.dumps(list(vocabulary), ensure_ascii=False).encode("utf-8"))
    return f"sha256:{digest.hexdigest()}"


def write_dataset(dataset: PreparedDataset, directory: str | Path) -> Path:
    """Écrit le dataset dans `directory` (créé au besoin) ; les mêmes données donnent les mêmes octets."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, filename in PART_FILES.items():
        (directory / filename).write_bytes(_serialize(getattr(dataset, name)))
    manifest = {
        "format_version": FORMAT_VERSION,
        "revision": dataset.revision,
        "vocabulary": dataset.vocabulary,
        "seed": dataset.seed,
        "coverage": dataset.coverage,
        "counts": {name: len(getattr(dataset, name)) for name in PART_FILES},
        "report": dataset.report,
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (directory / MANIFEST_FILE).write_bytes(text.encode("utf-8"))
    return directory


def read_dataset(directory: str | Path) -> PreparedDataset:
    """Relit un dataset écrit par `write_dataset` et vérifie que son contenu correspond à sa révision."""
    directory = Path(directory)
    manifest_path = directory / MANIFEST_FILE
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["format_version"] != FORMAT_VERSION:
            raise PrepareError(
                f"{manifest_path} : version de format {manifest['format_version']!r} inconnue "
                f"(ce code lit la version {FORMAT_VERSION})"
            )
        serialized = {name: (directory / filename).read_bytes() for name, filename in PART_FILES.items()}
    except FileNotFoundError as error:
        raise PrepareError(
            f"{error.filename} est absent : {directory} n'est pas un dataset préparé "
            "(voir tag-suggest-prepare)"
        ) from None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PrepareError(f"{manifest_path} est illisible ou incomplet : {error!r}") from None

    if _revision(serialized, manifest["vocabulary"]) != manifest["revision"]:
        raise PrepareError(
            f"{directory} : le contenu ne correspond plus à la révision {manifest['revision']} de "
            f"{MANIFEST_FILE} (fichier modifié après la préparation) : préparez le dataset de nouveau"
        )
    parts = {
        # `split("\n")` et non `splitlines()` : U+2028 peut se trouver tel quel dans un titre.
        name: pd.DataFrame(
            [json.loads(line) for line in content.decode("utf-8").split("\n") if line], columns=COLUMNS
        )
        for name, content in serialized.items()
    }
    return PreparedDataset(
        **parts,
        vocabulary=manifest["vocabulary"],
        coverage=manifest["coverage"],
        seed=manifest["seed"],
        report=manifest["report"],
        revision=manifest["revision"],
    )
