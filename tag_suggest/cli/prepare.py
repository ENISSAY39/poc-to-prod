"""Prépare le dataset de réentraînement : CSV du lab 1, posts de l'API, fichier de l'enseignant si présent.

    tag-suggest-prepare [--teacher-csv F] [--api-cache D] [--recent-test F] [--reference DOSSIER_ARTEFACT]
                        [--output D] [--seed N]

Le dossier de référence est l'artefact publié (`tag-suggest-download` le met dans lab1/artifacts/) :
son `test_post_ids.json` donne le test historique, son manifeste le vocabulaire de tags (ADR-0016).
Sans manifeste, le vocabulaire est recalculé sur le CSV du lab 1, comme à l'entraînement.

Les posts de l'API Stack Exchange, la source principale, viennent du cache de `tag-suggest-collect`.
Le fichier de l'enseignant est un ajout manuel facultatif : absent au chemin par défaut, la préparation
continue sans lui et le dit ; donné avec `--teacher-csv` et absent, c'est une erreur.

Le test récent est le fichier figé par `tag-suggest-collect` (jamais retiré au sort ici) : ses posts sont
absents de l'entraînement et de la validation, et leurs copies par titre normalisé en sont retirées.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tag_suggest import data, prepare
from tag_suggest.models.artifact import MANIFEST_FILE, ArtifactError, read_manifest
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


def reference_vocabulary(reference: Path, lab1_posts: pd.DataFrame) -> tuple[list[str], str]:
    """Le vocabulaire du modèle publié, à défaut celui qu'on recalcule sur le CSV du lab 1."""
    if (reference / MANIFEST_FILE).exists():
        return read_manifest(reference).vocabulary, f"manifeste de {reference}"
    return data.build_vocabulary(lab1_posts), "recalculé sur le CSV du lab 1 (pas de manifeste)"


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
        help="dossier de l'artefact publié : test historique et vocabulaire (défaut : %(default)s)",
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
    parser.add_argument("--output", type=Path, default=DATASET_DIR)
    parser.add_argument("--seed", type=int, default=data.DEFAULT_SEED, help="graine du découpage")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=prepare.DEFAULT_VAL_FRACTION,
        help="part de la validation dans ce qui reste après le test historique (défaut : %(default)s)",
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
        vocabulary, vocabulary_origin = reference_vocabulary(args.reference, lab1)
        api = prepare.read_api_posts(args.api_cache)
        recent = (
            prepare.read_recent_test(args.recent_test)
            if args.recent_test.exists()
            else pd.DataFrame(columns=prepare.COLUMNS)
        )
        # Le test récent d'abord : c'est son exemplaire d'un post qui fait foi, pas celui du cache.
        sources = [recent, lab1, teacher, api]
        dataset = prepare.prepare_dataset(
            pd.concat([posts for posts in sources if not posts.empty], ignore_index=True),
            vocabulary,
            test_ids,
            seed=args.seed,
            val_fraction=args.val_fraction,
            recent_test_ids=recent["post_id"],
        )
    except (prepare.PrepareError, ArtifactError) as error:
        raise SystemExit(f"Erreur : {error}") from None

    prepare.write_dataset(dataset, args.output)
    report = dataset.report
    print(
        f"{len(lab1)} posts du lab 1 + {len(teacher)} de l'enseignant + {len(api)} de l'API, "
        f"{report['without_vocabulary_tag']} sans tag du vocabulaire, {report['duplicates']} doublons"
    )
    print(f"{len(vocabulary)} tags ({vocabulary_origin}), couverture {dataset.coverage:.1%}")
    print(f"train/val/test historique = {len(dataset.train)}/{len(dataset.val)}/{len(dataset.test)} posts")
    if len(dataset.recent):
        print(f"test récent : {len(dataset.recent)} posts de {args.recent_test}")
    else:
        print("pas de test récent : lancez tag-suggest-collect (il le fige) puis préparez de nouveau")
    print(f"Révision {dataset.revision}\nÉcrit dans {args.output}")


if __name__ == "__main__":
    main()
