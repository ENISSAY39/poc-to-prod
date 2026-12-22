"""Prépare le dataset de réentraînement : CSV du lab 1, posts de l'API, fichier de l'enseignant si présent.

    tag-suggest-prepare [--teacher-csv F] [--api-cache D] [--recent-test F] [--reference DOSSIER_ARTEFACT]
                        [--min-tag-examples N] [--exclude-tags a,b] [--reserve-fraction F]
                        [--output D] [--seed N]

Le dossier de référence est l'artefact publié (`tag-suggest-download` le met dans lab1/artifacts/) :
son `test_post_ids.json` donne le test historique (ADR-0016). Le vocabulaire de tags, lui, vient des
données (ADR-0017) : tous les tags qui ont au moins `--min-tag-examples` posts d'entraînement, sauf
ceux de `--exclude-tags` (par défaut les catégories de question `advice`, `best-practices` et
`tooling-recommendation`). Le modèle publié n'en décide plus rien.

Les posts de l'API Stack Exchange, la source principale, viennent du cache de `tag-suggest-collect`.
Le fichier de l'enseignant est un ajout manuel facultatif : absent au chemin par défaut, la préparation
continue sans lui et le dit ; donné avec `--teacher-csv` et absent, c'est une erreur.

Le test récent est le fichier figé par `tag-suggest-collect` (jamais retiré au sort ici) : ses posts sont
absents de l'entraînement et de la validation, et leurs copies par titre normalisé en sont retirées.
Ceux qui n'ont aucun tag du vocabulaire sont écartés du test (la commande les compte).

Les posts que la collecte incrémentale a ramenés après l'instant de départ du test récent (celui de
`state.json`, dans `--api-cache`) sont les nouveaux posts : `--reserve-fraction` d'entre eux (20 % par
défaut) restent hors entraînement et validation, pour renouveler un jour le test récent à la main. Le
tirage ne dépend que de l'identifiant du post ; la liste est dans `dataset.json`. Sans `state.json`,
rien n'est réservé.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tag_suggest import data, prepare
from tag_suggest.paths import ARTIFACTS_DIR, DATASET_DIR, RECENT_TEST_FILE, STACKEXCHANGE_DIR, TEACHER_CSV

TEST_IDS_FILE = "test_post_ids.json"


def _require_file(path: Path, hint: str) -> Path:
    if not path.is_file():
        raise prepare.PrepareError(f"{path} est introuvable : {hint}")
    return path


def _read_test_ids(reference: Path) -> list[int]:
    path = _require_file(
        reference / TEST_IDS_FILE,
        "le test historique vient de l'artefact publié ; téléchargez-le (tag-suggest-download) "
        "ou indiquez son dossier avec --reference",
    )
    try:
        ids = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
            raise ValueError("une liste non vide d'entiers est attendue")
    except ValueError as error:
        raise prepare.PrepareError(f"{path} est illisible : {error}") from None
    return ids


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lab1-csv", type=Path, default=data.DEFAULT_CSV)
    parser.add_argument(
        "--teacher-csv",
        type=Path,
        help=f"fichier de l'enseignant, facultatif (défaut : {TEACHER_CSV}, ignoré s'il est absent)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=ARTIFACTS_DIR / "classic",
        help="dossier de l'artefact publié : test historique (défaut : %(default)s)",
    )
    parser.add_argument(
        "--api-cache",
        type=Path,
        default=STACKEXCHANGE_DIR,
        help="cache de tag-suggest-collect, facultatif (défaut : %(default)s)",
    )
    parser.add_argument(
        "--recent-test",
        type=Path,
        default=RECENT_TEST_FILE,
        help="test récent figé par tag-suggest-collect, facultatif (défaut : %(default)s)",
    )
    parser.add_argument(
        "--min-tag-examples",
        type=int,
        default=prepare.DEFAULT_MIN_TAG_EXAMPLES,
        help="posts d'entraînement qu'un tag doit avoir pour entrer au vocabulaire (défaut : %(default)s)",
    )
    parser.add_argument(
        "--exclude-tags",
        default=",".join(prepare.DEFAULT_EXCLUDED_TAGS),
        help="tags exclus du vocabulaire, séparés par des virgules ; vide : aucun (défaut : %(default)s)",
    )
    parser.add_argument(
        "--reserve-fraction",
        type=float,
        default=prepare.DEFAULT_RESERVE_FRACTION,
        help="part des nouveaux posts de l'API gardée hors entraînement et validation, entre 0 et 1 "
        "(défaut : %(default)s)",
    )
    parser.add_argument("--output", type=Path, default=DATASET_DIR)
    parser.add_argument("--seed", type=int, default=data.DEFAULT_SEED, help="graine du découpage")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=prepare.DEFAULT_VAL_FRACTION,
        help="part de la validation dans ce qui reste après les tests (défaut : %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        test_ids = _read_test_ids(args.reference)
        lab1 = prepare.read_lab1_csv(_require_file(args.lab1_csv, "voir --lab1-csv"))
        teacher_path = args.teacher_csv or TEACHER_CSV
        if args.teacher_csv is None and not teacher_path.is_file():
            # Ajout manuel facultatif : sans lui, le lab 1 et l'API suffisent.
            teacher = pd.DataFrame(columns=prepare.COLUMNS)
            print(f"Pas de fichier de l'enseignant ({teacher_path}) : ajout facultatif, ignoré")
        else:
            teacher_file = _require_file(
                teacher_path, "le fichier de l'enseignant n'est pas dans Git : voir --teacher-csv"
            )
            teacher = prepare.read_teacher_csv(teacher_file)
        api = prepare.read_api_posts(args.api_cache)
        reserve_after = prepare.read_collection_start(args.api_cache)
        recent = (
            prepare.read_recent_test(args.recent_test)
            if args.recent_test.exists()
            else pd.DataFrame(columns=prepare.COLUMNS)
        )
        # Le test récent d'abord : c'est son exemplaire d'un post qui fait foi, pas celui du cache.
        sources = [recent, lab1, teacher, api]
        dataset = prepare.prepare_dataset(
            pd.concat([posts for posts in sources if not posts.empty], ignore_index=True),
            test_ids,
            seed=args.seed,
            val_fraction=args.val_fraction,
            recent_test_ids=recent["post_id"],
            min_tag_examples=args.min_tag_examples,
            excluded_tags=[tag.strip() for tag in args.exclude_tags.split(",") if tag.strip()],
            reserve_after=reserve_after,
            reserve_fraction=args.reserve_fraction,
        )
    except prepare.PrepareError as error:
        raise SystemExit(f"Erreur : {error}") from None

    prepare.write_dataset(dataset, args.output)
    report = dataset.report
    print(
        f"{len(lab1)} posts du lab 1 + {len(teacher)} de l'enseignant + {len(api)} de l'API, "
        f"{report['without_vocabulary_tag']} sans tag du vocabulaire, {report['duplicates']} doublons"
    )
    print(
        f"{len(dataset.vocabulary)} tags au vocabulaire (au moins {dataset.min_tag_examples} posts "
        f"d'entraînement, sur {report['distinct_tags']} tags distincts), couverture {dataset.coverage:.1%}"
    )
    if dataset.excluded_tags:
        print(f"tags exclus : {', '.join(dataset.excluded_tags)}")
    if dataset.reserved is not None:
        print(
            f"{dataset.reserved['count']} posts réservés ({dataset.reserved['fraction']:.0%} des nouveaux "
            f"posts de l'API, plus récents que {dataset.reserved['after']}), hors entraînement et validation"
        )
    print(f"train/val/test historique = {len(dataset.train)}/{len(dataset.val)}/{len(dataset.test)} posts")
    if len(dataset.recent):
        print(
            f"test récent : {len(dataset.recent)} posts de {args.recent_test} "
            f"({report['recent_without_vocabulary_tag']} sans tag du vocabulaire, écartés)"
        )
    elif len(recent):
        print(f"test récent : aucun des {len(recent)} posts de {args.recent_test} n'a de tag du vocabulaire")
    else:
        print("pas de test récent : lancez tag-suggest-collect (il le fige) puis préparez de nouveau")
    print(f"Révision {dataset.revision}\nÉcrit dans {args.output}")


if __name__ == "__main__":
    main()
