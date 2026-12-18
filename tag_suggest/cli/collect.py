"""Collecte des posts de l'API Stack Exchange et fige le test récent (ADR-0016).

    STACKEXCHANGE_KEY=... tag-suggest-collect [--target N] [--recent-size N] [--max-requests N]
                                              [--cache-dir D] [--recent-test F] [--reference D]

La clé API gratuite (stackapps.com) se lit dans la variable d'environnement `STACKEXCHANGE_KEY`, jamais
dans un argument, un fichier ou un log : 10 000 requêtes par jour. Sans clé, la commande marche avec le
quota réduit de l'API (300 requêtes par jour). Chaque requête rend 100 posts ; seuls l'identifiant, la
date, le titre et les tags sont gardés, dans `data/stackexchange/`.

Une collecte interrompue (quota épuisé, panne réseau, Ctrl-C) reprend en relançant la même commande, sans
refaire les requêtes déjà faites. Le test récent (`--recent-size` posts des 12 derniers mois qui ont un tag
du vocabulaire) est tiré une seule fois, dans `data/recent_test.jsonl` : s'il existe, la commande n'y
touche pas.
Le vocabulaire est celui de l'artefact de référence (`--reference`), comme pour `tag-suggest-prepare`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import httpx

from tag_suggest import data, prepare, stackexchange
from tag_suggest.cli.prepare import reference_vocabulary
from tag_suggest.models.artifact import ArtifactError
from tag_suggest.paths import ARTIFACTS_DIR, RECENT_TEST_FILE, STACKEXCHANGE_DIR

KEY_VARIABLE = "STACKEXCHANGE_KEY"


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """`transport`, `now` et `sleep` ne servent qu'aux tests (fausse API, sans réseau ni attente)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--target",
        type=int,
        default=stackexchange.DEFAULT_TARGET,
        help="posts à collecter, à égalité entre les années depuis 2010, arrondi à la page de 100 "
        "(défaut : %(default)s)",
    )
    parser.add_argument(
        "--recent-size",
        type=int,
        default=stackexchange.DEFAULT_RECENT_SIZE,
        help="taille du test récent, tiré une seule fois ; 0 pour ne pas en tirer (défaut : %(default)s)",
    )
    parser.add_argument(
        "--max-requests", type=int, help="s'arrête après ce nombre de requêtes (la suite reprend ensuite)"
    )
    parser.add_argument("--cache-dir", type=Path, default=STACKEXCHANGE_DIR, help="défaut : %(default)s")
    parser.add_argument("--recent-test", type=Path, default=RECENT_TEST_FILE, help="défaut : %(default)s")
    parser.add_argument(
        "--reference",
        type=Path,
        default=ARTIFACTS_DIR / "classic",
        help="dossier de l'artefact publié, dont le vocabulaire sert au test récent (défaut : %(default)s)",
    )
    parser.add_argument("--lab1-csv", type=Path, default=data.DEFAULT_CSV)
    args = parser.parse_args(argv)

    key = os.environ.get(KEY_VARIABLE, "").strip() or None
    if key:
        print(f"Clé API lue dans {KEY_VARIABLE} : 10 000 requêtes par jour")
    else:
        print(f"Sans clé ({KEY_VARIABLE} absente) : 300 requêtes par jour seulement")

    try:
        recent_test_path, vocabulary = None, ()
        if args.recent_size > 0:
            recent_test_path = args.recent_test
            if recent_test_path.exists():
                print(f"Test récent déjà figé ({recent_test_path}) : il n'est pas retiré")
            else:
                lab1 = prepare.read_lab1_csv(args.lab1_csv)
                vocabulary, origin = reference_vocabulary(args.reference, lab1)
                print(f"Vocabulaire : {len(vocabulary)} tags ({origin})")
        report = stackexchange.collect(
            args.cache_dir,
            key=key,
            target=args.target,
            recent_test_path=recent_test_path,
            vocabulary=vocabulary,
            recent_size=args.recent_size,
            max_requests=args.max_requests,
            transport=transport,
            now=now,
            sleep=sleep,
        )
    except (stackexchange.CollectError, prepare.PrepareError, ArtifactError, OSError) as error:
        raise SystemExit(f"Erreur : {error}") from None

    print(
        f"{report.requests} requêtes faites, {report.requests_left} restantes, "
        f"{report.posts} posts dans {args.cache_dir}"
    )
    if report.quota_remaining is not None:
        print(f"Quota restant annoncé par l'API : {report.quota_remaining}")
    if report.recent_test_new:
        size = f"{report.recent_test} posts"
        if report.recent_test < args.recent_size:
            size += f" sur {args.recent_size} demandés (trop peu de posts récents avec un tag du vocabulaire)"
        print(f"Test récent figé : {size}, dans {args.recent_test}")
    elif recent_test_path is not None and not report.recent_test:
        print("Test récent : pas encore tiré (il l'est quand toutes ses requêtes sont faites)")
    if report.stopped == "quota":
        sys.stdout.flush()
        raise SystemExit(
            f"Quota de l'API épuisé : relancez la même commande après sa réinitialisation (le lendemain) ; "
            f"la collecte reprend sans refaire les {report.requests} requêtes faites."
        )
    if report.stopped == "max_requests":
        print(f"Arrêt après {report.requests} requêtes (--max-requests) : relancez pour continuer.")


if __name__ == "__main__":
    main()
