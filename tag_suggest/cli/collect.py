"""Collecte des posts de l'API Stack Exchange et fige le test récent (ADR-0016).

    STACKEXCHANGE_KEY=... tag-suggest-collect [--incremental [--stable-days N]] [--target N]
                                              [--recent-size N] [--max-requests N]
                                              [--cache-dir D] [--recent-test F]

La clé API gratuite (stackapps.com) se lit dans la variable d'environnement `STACKEXCHANGE_KEY`, jamais
dans un argument, un fichier ou un log : 10 000 requêtes par jour. Sans clé, la commande marche avec le
quota réduit de l'API (300 requêtes par jour). Chaque requête rend 100 posts ; seuls l'identifiant, la
date, le titre et les tags sont gardés, dans `data/stackexchange/`.

Une collecte interrompue (quota épuisé, panne réseau, Ctrl-C) reprend en relançant la même commande, sans
refaire les requêtes déjà faites. Tout l'état de reprise tient dans un seul dossier (`--cache-dir`, défaut
`data/stackexchange/` : `pages.jsonl` et `state.json`), qu'un workflow peut mettre en cache. Le test récent
(`--recent-size` posts tirés au hasard parmi ceux des 12 derniers mois, quels que soient leurs tags,
ADR-0017) est tiré une seule fois, dans `data/recent_test_all_tags.jsonl` : s'il existe, la commande n'y
touche pas. S'il manque alors que la collecte est faite, `--max-requests 0` le tire du cache sans aucune
requête à l'API.

Sans `--incremental`, la collecte reste figée à l'instant de départ noté dans `state.json` : une relance
ne ramène aucune question plus récente. Avec `--incremental`, une fois les requêtes par année faites
(si elles le sont, rien n'est refait), la commande ramène les questions posées depuis cet instant jusqu'à
maintenant moins `--stable-days` jours (7 par défaut : le temps que les tags se stabilisent), page après
page. Un repère « collecté jusqu'à » (`collected_until`, dans `state.json`) n'avance que lorsqu'une page
est enregistrée : une relance reprend là où la précédente s'est arrêtée. Les posts ajoutés (requêtes de
clé `i:...`) sont lus tels quels par `tag-suggest-prepare`.

La commande ne pose jamais de question : elle peut tourner sans surveillance. Codes de sortie :

    0  collecte complète : toutes les requêtes du plan sont faites (et le test récent est figé), et avec
       --incremental, le repère a atteint maintenant moins --stable-days jours
    1  erreur qui demande une intervention : clé refusée, réponse inattendue, cache abîmé, fichier absent
    2  mauvais arguments (argparse)
    3  incomplète, à reprendre en relançant la même commande : quota épuisé, panne réseau ou API
       indisponible, Ctrl-C, ou arrêt demandé par --max-requests
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

import httpx

from tag_suggest import stackexchange
from tag_suggest.paths import RECENT_TEST_FILE, STACKEXCHANGE_DIR

KEY_VARIABLE = "STACKEXCHANGE_KEY"
RESUME_NOTE = "les requêtes déjà faites ne sont pas refaites."
EXIT_COMPLETE = 0
EXIT_ERROR = 1
EXIT_RESUME = 3  # le 2 est celui d'argparse (arguments invalides)


def _stop(code: int, message: str) -> NoReturn:
    print(message, file=sys.stderr)
    raise SystemExit(code)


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
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="collecte aussi les questions posées depuis l'instant de départ, jusqu'à maintenant moins "
        "--stable-days jours (sans cette option, la collecte reste figée à son instant de départ)",
    )
    parser.add_argument(
        "--stable-days",
        type=int,
        default=stackexchange.STABLE_DAYS,
        help="avec --incremental : âge minimal d'une question, en jours, pour que ses tags soient stabilisés "
        "(défaut : %(default)s)",
    )
    parser.add_argument("--cache-dir", type=Path, default=STACKEXCHANGE_DIR, help="défaut : %(default)s")
    parser.add_argument("--recent-test", type=Path, default=RECENT_TEST_FILE, help="défaut : %(default)s")
    args = parser.parse_args(argv)
    if args.stable_days < 0:
        parser.error("--stable-days ne peut pas être négatif")

    key = os.environ.get(KEY_VARIABLE, "").strip() or None
    if key:
        print(f"Clé API lue dans {KEY_VARIABLE} : 10 000 requêtes par jour")
    else:
        print(f"Sans clé ({KEY_VARIABLE} absente) : 300 requêtes par jour seulement")

    recent_test_path = args.recent_test if args.recent_size > 0 else None
    if recent_test_path is not None and recent_test_path.exists():
        print(f"Test récent déjà figé ({recent_test_path}) : il n'est pas retiré")
    try:
        report = stackexchange.collect(
            args.cache_dir,
            key=key,
            target=args.target,
            recent_test_path=recent_test_path,
            recent_size=args.recent_size,
            max_requests=args.max_requests,
            incremental=args.incremental,
            stable_days=args.stable_days,
            transport=transport,
            now=now,
            sleep=sleep,
        )
    except stackexchange.CollectError as error:
        if error.resumable:
            _stop(EXIT_RESUME, f"Erreur : {error}. Relancez la même commande pour reprendre : {RESUME_NOTE}")
        _stop(EXIT_ERROR, f"Erreur : {error}")
    except OSError as error:
        _stop(EXIT_ERROR, f"Erreur : {error}")
    except KeyboardInterrupt:
        _stop(EXIT_RESUME, f"Interrompu : relancez la même commande pour reprendre : {RESUME_NOTE}")

    print(
        f"{report.requests} requêtes faites, {report.requests_left} restantes, "
        f"{report.posts} posts dans {args.cache_dir}"
    )
    if args.incremental:
        moment = report.collected_until.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"Collecte incrémentale : questions collectées jusqu'au {moment}")
    if report.quota_remaining is not None:
        print(f"Quota restant annoncé par l'API : {report.quota_remaining}")
    if report.recent_test_new:
        size = f"{report.recent_test} posts"
        if report.recent_test < args.recent_size:
            size += f" sur {args.recent_size} demandés (trop peu de posts récents collectés)"
        print(f"Test récent figé : {size}, dans {args.recent_test}")
    elif recent_test_path is not None and not report.recent_test:
        print("Test récent : pas encore tiré (il l'est quand toutes ses requêtes sont faites)")
    if report.stopped == "quota":
        sys.stdout.flush()
        _stop(
            EXIT_RESUME,
            "Quota de l'API épuisé : relancez la même commande après sa réinitialisation (le lendemain) ; "
            f"{RESUME_NOTE}",
        )
    if report.stopped == "max_requests":
        sys.stdout.flush()
        _stop(EXIT_RESUME, f"Arrêt après {report.requests} requêtes (--max-requests) : relancez")


if __name__ == "__main__":
    main()
