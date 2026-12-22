"""Préparation du dataset de réentraînement (ADR-0016, ADR-0017) : sources -> format commun -> dataset.

Ce module ne dépend d'aucun modèle (ni torch ni scikit-learn) : il lit les sources, les ramène
à un format commun, met les test sets à part, dédoublonne, découpe en entraînement et validation,
puis en tire le vocabulaire de tags et y restreint chaque partie.

Le vocabulaire vient des données, et non du modèle publié (ADR-0017) : ce sont tous les tags qui ont
au moins `min_tag_examples` posts d'entraînement, sauf les tags exclus (des catégories de question,
pas des technologies).

Format commun : un post par ligne, colonnes `post_id` (entier), `date` (ISO 8601 ou absente),
`title`, `tags` (liste) et `source` (`lab1`, `teacher`, `api` : l'API Stack Exchange).

Deux test sets figés, jamais utilisés à l'entraînement ni à la validation : le test historique
(les posts du test set du premier entraînement, désignés par leurs identifiants) et le test récent
(des posts récents de l'API, tirés une fois par `tag-suggest-collect`, désignés par leurs identifiants).

Une **réserve** s'y ajoute : 20 % des nouveaux posts (ceux que la collecte incrémentale a ramenés après
l'instant de départ du test récent figé) restent hors entraînement et validation, pour renouveler un
jour le test récent à la main. Le tirage est le hachage de l'identifiant du post : le même post est
toujours réservé, ou jamais, quels que soient les autres posts, leur ordre et la graine du découpage.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tag_suggest import data, stackexchange

COLUMNS = ["post_id", "date", "title", "tags", "source"]

# Un dataset préparé est un dossier : une partie par fichier JSON Lines (un post par ligne) et un
# `dataset.json` qui décrit l'ensemble.
PART_FILES = {
    "train": "train.jsonl",
    "val": "validation.jsonl",
    "test": "test_historical.jsonl",
    "recent": "test_recent.jsonl",
}
MANIFEST_FILE = "dataset.json"
# Version 2 : ajoute le test récent (toujours écrit, vide si la collecte n'a pas eu lieu). Un dataset
# de version 1, préparé avant, reste lisible : sans test récent, avec la même révision qu'avant.
# Version 3 : mêmes fichiers, vocabulaire tiré des données (`min_tag_examples`, `excluded_tags`).
# Les versions 1 et 2 (vocabulaire imposé de 50 tags) restent lisibles.
FORMAT_VERSION = 3
PARTS_BY_VERSION = {1: ("train", "val", "test"), 2: tuple(PART_FILES), 3: tuple(PART_FILES)}


DEFAULT_VAL_FRACTION = 0.1  # part de la validation dans ce qui reste une fois les tests retirés
DEFAULT_MIN_TAG_EXAMPLES = 10  # posts d'entraînement qu'un tag doit avoir pour entrer au vocabulaire
# Des types de question (ouvertes, ajoutés par Stack Overflow en 2025), pas des technologies.
DEFAULT_EXCLUDED_TAGS = ("advice", "best-practices", "tooling-recommendation")
DEFAULT_RESERVE_FRACTION = 0.2  # part des nouveaux posts gardée hors entraînement et validation
RESERVE_SALT = "tag-suggest-reserve-v1"  # change le tirage s'il change : ne pas y toucher sans raison
RESERVE_BUCKETS = 1_000_000


class PrepareError(Exception):
    """Les données ne permettent pas de préparer le dataset ; le message dit quoi corriger."""


@dataclass
class PreparedDataset(data.Dataset):
    """Un `data.Dataset` dont `test` est le test historique figé, avec sa provenance.

    `recent` est le test récent figé (vide pour un dataset préparé sans collecte). `seed` est la
    graine du découpage entraînement / validation. `report` compte ce que la préparation a lu et
    écarté (aucun contenu de post). `min_tag_examples` est le seuil dont vient le vocabulaire,
    `None` pour un dataset de version 1 ou 2 (vocabulaire imposé). `reserved` décrit les nouveaux
    posts mis en réserve (absents de toutes les parties).
    """

    seed: int
    report: dict
    revision: str  # empreinte du contenu (`sha256:...`), notée dans le manifeste des artefacts
    recent: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=COLUMNS))
    min_tag_examples: int | None = None
    excluded_tags: list[str] = field(default_factory=list)
    # La réserve (`fraction`, `after`, `count`, `post_ids`), `None` si la préparation n'en faisait pas.
    reserved: dict | None = None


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


def _from_records(records: list[dict], source: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "post_id": pd.Series([record["post_id"] for record in records], dtype="int64"),
            "date": [record["date"] for record in records],
            "title": [record["title"] for record in records],
            "tags": [list(record["tags"]) for record in records],
            "source": source,
        },
        columns=COLUMNS,
    )


def read_api_posts(cache_dir: str | Path) -> pd.DataFrame:
    """Lit les posts collectés par `tag-suggest-collect` (cache `pages.jsonl`) dans le format commun.

    Un dossier sans cache donne aucun post : la collecte est facultative.
    """
    try:
        records = stackexchange.read_posts(cache_dir)
        return _from_records(records, "api")
    except (stackexchange.CollectError, OSError, KeyError, TypeError) as error:
        raise PrepareError(f"cache de collecte illisible : {error}") from None


def read_collection_start(cache_dir: str | Path) -> str | None:
    """L'instant de départ de la collecte (fin du test récent figé), `None` sans `state.json`."""
    try:
        return stackexchange.read_anchor(cache_dir)
    except stackexchange.CollectError as error:
        raise PrepareError(f"état de la collecte illisible : {error}") from None


def read_recent_test(path: str | Path) -> pd.DataFrame:
    """Lit le test récent figé (`data/recent_test.jsonl`) dans le format commun."""
    try:
        return _from_records(stackexchange.read_recent_test(path), "api")
    except (stackexchange.CollectError, KeyError, TypeError) as error:
        raise PrepareError(f"{path} est illisible : {error}") from None


def is_reserved(post_id: int, fraction: float) -> bool:
    """Ce post fait-il partie de la réserve ? Une fonction de son seul identifiant (hachage stable)."""
    digest = hashlib.sha256(f"{RESERVE_SALT}:{int(post_id)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % RESERVE_BUCKETS < fraction * RESERVE_BUCKETS


def prepare_dataset(
    posts: pd.DataFrame,
    historical_test_ids: Collection[int],
    *,
    seed: int = data.DEFAULT_SEED,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    recent_test_ids: Collection[int] = (),
    min_tag_examples: int = DEFAULT_MIN_TAG_EXAMPLES,
    excluded_tags: Collection[str] = DEFAULT_EXCLUDED_TAGS,
    reserve_after: str | None = None,
    reserve_fraction: float = DEFAULT_RESERVE_FRACTION,
) -> PreparedDataset:
    """Prépare le dataset à partir de posts au format commun (toutes sources concaténées).

    Le test historique est formé exactement des posts de `historical_test_ids`, le test récent de ceux
    de `recent_test_ids` (le premier exemplaire d'un identifiant gagne). Le reste est dédoublonné
    (par identifiant, puis par titre normalisé, le premier gagne ; un post qui reprend l'identifiant
    ou le titre d'un post d'un test set est retiré : le test set garde le sien, quelle que soit sa
    source) puis découpé en entraînement et validation, de façon reproductible à graine fixée.

    Le vocabulaire est ensuite tiré de l'entraînement : les tags qui y ont au moins `min_tag_examples`
    posts, sans ceux de `excluded_tags`. Chaque partie, tests compris, est restreinte à ce
    vocabulaire ; les posts qui n'y gardent aucun tag sont exclus. Un post du test historique ne peut
    pas l'être (c'est une erreur : le test doit rester le même d'un réentraînement à l'autre).

    Avec `reserve_after` (l'instant de départ de la collecte, `AAAA-MM-JJTHH:MM:SSZ`), une part
    `reserve_fraction` des posts de l'API plus récents que lui est mise en réserve, après le
    dédoublonnage et avant le découpage : elle n'est ni dans l'entraînement, ni dans la validation, ni
    dans le vocabulaire. Les posts des test sets ne sont jamais réservés.
    """
    if min_tag_examples < 1:
        raise PrepareError(f"le seuil d'exemples par tag doit valoir au moins 1 (reçu {min_tag_examples})")
    if not 0.0 <= reserve_fraction <= 1.0:
        raise PrepareError(f"la part de posts réservés doit être entre 0 et 1 (reçu {reserve_fraction})")
    excluded = set(excluded_tags)
    posts = posts.assign(
        tags=[list(dict.fromkeys(tag for tag in tags if tag not in excluded)) for tags in posts["tags"]]
    )

    historical, in_historical = _pick(posts, historical_test_ids, "historique")
    recent, in_recent = _pick(posts, recent_test_ids, "récent")

    rest = posts[~in_historical & ~in_recent]
    n_rest = len(rest)
    titles = rest["title"].map(normalize_title)
    test_titles = set(historical["title"].map(normalize_title)) | set(recent["title"].map(normalize_title))
    keep = ~rest["post_id"].duplicated() & ~titles.duplicated() & ~titles.isin(test_titles)
    rest = rest[keep].sort_values("post_id").reset_index(drop=True)
    n_duplicates = n_rest - len(rest)

    reserved = None
    if reserve_after is not None:
        # Les dates de l'API ont la forme `AAAA-MM-JJTHH:MM:SSZ` : l'ordre des textes est celui du temps.
        newer = rest["date"].map(lambda date: isinstance(date, str) and date > reserve_after).astype(bool)
        picked = rest["post_id"].map(lambda post_id: is_reserved(post_id, reserve_fraction)).astype(bool)
        chosen = (rest["source"] == "api") & newer & picked
        reserved_ids = sorted(int(post_id) for post_id in rest[chosen]["post_id"])
        rest = rest[~chosen].reset_index(drop=True)
        reserved = {
            "fraction": reserve_fraction,
            "after": reserve_after,
            "count": len(reserved_ids),
            "post_ids": reserved_ids,
        }

    order = np.random.default_rng(seed).permutation(len(rest))
    n_val = int(len(rest) * val_fraction)
    val = rest.iloc[order[:n_val]].reset_index(drop=True)
    train = rest.iloc[order[n_val:]].reset_index(drop=True)

    vocabulary = data.frequent_tags(train, min_tag_examples)
    if not vocabulary:
        raise PrepareError(
            f"aucun tag n'a {min_tag_examples} posts d'entraînement : collectez plus de posts ou baissez "
            "le seuil (--min-tag-examples)"
        )
    kept_historical = data.restrict_to_vocabulary(historical, vocabulary)
    if len(kept_historical) < len(historical):
        lost = sorted(set(historical["post_id"]) - set(kept_historical["post_id"]))
        raise PrepareError(
            f"{len(lost)} post(s) du test historique n'ont aucun tag du vocabulaire, par exemple "
            f"{[int(post_id) for post_id in lost[:5]]} : baissez le seuil (--min-tag-examples)"
        )
    kept_recent = data.restrict_to_vocabulary(recent, vocabulary)
    usable = len(data.restrict_to_vocabulary(posts, vocabulary))

    parts = {
        "train": data.restrict_to_vocabulary(train, vocabulary),
        "val": data.restrict_to_vocabulary(val, vocabulary),
        "test": kept_historical,
        "recent": kept_recent,
    }
    return PreparedDataset(
        **parts,
        vocabulary=vocabulary,
        coverage=usable / len(posts) if len(posts) else 0.0,
        seed=seed,
        report={
            "read": len(posts),
            "without_vocabulary_tag": len(posts) - usable,
            "duplicates": n_duplicates,
            "distinct_tags": len({tag for tags in train["tags"] for tag in tags}),
            "recent_without_vocabulary_tag": len(recent) - len(kept_recent),
        },
        revision=_revision({name: _serialize(part) for name, part in parts.items()}, vocabulary),
        min_tag_examples=min_tag_examples,
        excluded_tags=sorted(excluded),
        reserved=reserved,
    )


def _pick(posts: pd.DataFrame, ids: Collection[int], name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Les posts d'un test set (exactement `ids`) et le masque de leurs exemplaires dans `posts`."""
    wanted = {int(post_id) for post_id in ids}
    mask = posts["post_id"].isin(wanted)
    picked = posts[mask].drop_duplicates("post_id").sort_values("post_id").reset_index(drop=True)
    missing = wanted - set(picked["post_id"])
    if missing:
        raise PrepareError(
            f"{len(missing)} post(s) du test {name} sont introuvables parmi les sources, "
            f"par exemple {sorted(missing)[:5]}"
        )
    return picked, mask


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
    """Empreinte des fichiers de chaque partie et du vocabulaire (pas du reste de `dataset.json`).

    Les parties sont celles du format du dataset : la révision d'un dataset de version 1 (sans test
    récent) ne change donc pas.
    """
    digest = hashlib.sha256()
    for name, content in serialized.items():
        digest.update(f"{name}\0".encode())
        digest.update(content)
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
        "min_tag_examples": dataset.min_tag_examples,
        "excluded_tags": dataset.excluded_tags,
        "seed": dataset.seed,
        "coverage": dataset.coverage,
        "counts": {name: len(getattr(dataset, name)) for name in PART_FILES},
        "report": dataset.report,
    }
    if dataset.reserved is not None:
        manifest["reserved"] = dataset.reserved
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (directory / MANIFEST_FILE).write_bytes(text.encode("utf-8"))
    return directory


def read_dataset(directory: str | Path) -> PreparedDataset:
    """Relit un dataset écrit par `write_dataset` et vérifie que son contenu correspond à sa révision."""
    directory = Path(directory)
    manifest_path = directory / MANIFEST_FILE
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        version = manifest["format_version"]
        if version not in PARTS_BY_VERSION:
            raise PrepareError(
                f"{manifest_path} : version de format {version!r} inconnue "
                f"(ce code lit les versions {', '.join(map(str, PARTS_BY_VERSION))})"
            )
        serialized = {name: (directory / PART_FILES[name]).read_bytes() for name in PARTS_BY_VERSION[version]}
        rule = (manifest["min_tag_examples"], manifest["excluded_tags"]) if version >= 3 else (None, [])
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
        min_tag_examples=rule[0],
        excluded_tags=rule[1],
        reserved=manifest.get("reserved"),
    )
