"""Collecte de posts par l'API Stack Exchange (ADR-0016).

Ce module ne dépend d'aucun modèle (ni torch ni scikit-learn) : seulement `httpx`.

Chaque requête demande les 100 premières questions postées après un instant donné (`fromdate`),
jusqu'à la fin de la période (`todate`). Pour chaque année depuis 2010, les instants suivent une
suite de Weyl (le nombre d'or) : toute série de requêtes reste bien répartie dans l'année (autant
de matins que de soirs, de lundis que de dimanches), le nombre de requêtes par année est le même
pour toutes, et augmenter le volume cible ajoute des requêtes sans refaire les premières. Une
requête est identifiée par une clé (`y2014:7` : instant n° 7 de 2014), ce qui permet de reprendre
une collecte interrompue sans refaire ce qui est fait.

Le plan par années s'arrête à l'instant de départ de la collecte (`anchor`, noté dans `state.json`).
Le mode incrémental (`collect(..., incremental=True)`) ramène ensuite les questions posées depuis :
un repère « collecté jusqu'à » (`collected_until`, dans `state.json`, égal à l'instant de départ au
début) avance de page en page jusqu'à maintenant moins `STABLE_DAYS` jours, le temps que les tags d'une
question se stabilisent. Chaque page est une requête de clé `i:<instant>` ; le repère n'avance que
lorsque la page est enregistrée, et la page note elle-même où elle s'arrête (`next`) : un arrêt entre
l'écriture de la page et celle de `state.json` ne la fait pas refaire.
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np

API_URL = "https://api.stackexchange.com/2.3/questions"
SITE = "stackoverflow"
FIRST_YEAR = 2010
PAGE_SIZE = 100  # le maximum de l'API
DEFAULT_TARGET = 50_000
DEFAULT_RECENT_SIZE = 2_000  # taille du test récent
RECENT_OVERSAMPLE = 2  # deux fois plus de posts que le test n'en garde : tiré au hasard parmi eux
RECENT_DAYS = 365  # « les 12 derniers mois »
DEFAULT_SEED = 42  # graine du tirage du test récent
STABLE_DAYS = 7  # une question plus récente n'est pas collectée : ses tags peuvent encore changer
INCREMENTAL_PREFIX = "i:"  # préfixe des clés de requête du mode incrémental (`y2014:7`, `r:3` : les autres)

PAGES_FILE = "pages.jsonl"  # une ligne par requête faite : sa clé et les posts reçus
STATE_FILE = "state.json"  # l'instant de départ, le repère « collecté jusqu'à » et le backoff en cours
GOLDEN_RATIO_FRACTION = 0.6180339887498949


class CollectError(Exception):
    """La collecte s'est arrêtée (API injoignable, réponse refusée ou inattendue). Ce qui est fait reste.

    `resumable` : relancer la même commande plus tard peut suffire (panne réseau, API indisponible,
    quota ou débit dépassé) ; sinon l'erreur demande une intervention (clé refusée, réponse inattendue,
    cache abîmé).
    """

    def __init__(self, message: str, *, resumable: bool = False):
        super().__init__(message)
        self.resumable = resumable


# Erreurs de l'API qui passent d'elles-mêmes : 500 (interne), 502 (débit ou quota dépassé), 503 (arrêt).
TRANSIENT_ERROR_IDS = {500, 502, 503}


@dataclass(frozen=True)
class Request:
    key: str
    fromdate: int
    todate: int


@dataclass
class CollectReport:
    requests: int  # requêtes faites pendant cet appel
    requests_left: int  # requêtes du plan qui restent à faire
    posts: int  # posts dans le cache, toutes collectes confondues
    stopped: str | None  # pourquoi la collecte s'est arrêtée avant la fin : `quota` ou `max_requests`
    quota_remaining: int | None  # dernier quota restant annoncé par l'API
    recent_test: int  # posts du test récent figé (0 : pas encore tiré)
    recent_test_new: bool  # le test récent a été tiré pendant cet appel
    collected_until: datetime  # le repère : les questions posées jusque-là sont collectées (mode incrémental)


def _epoch(moment: datetime) -> int:
    return int(moment.timestamp())


def _spread(start: datetime, end: datetime, index: int) -> tuple[int, int]:
    """Le `index`-ième instant de la suite de Weyl dans [start, end], et la fin de la période."""
    fraction = ((index + 1) * GOLDEN_RATIO_FRACTION) % 1.0
    return _epoch(start + (end - start) * fraction), _epoch(end)


def plan(now: datetime, target: int, recent_requests: int = 0, first_year: int = FIRST_YEAR) -> list[Request]:
    """Les requêtes de la collecte, dans l'ordre : d'abord celles du test récent, puis une page de
    chaque année à tour de rôle (si l'on s'arrête en route, toutes les années sont couvertes).

    `target` est arrondi à la page : chaque année reçoit `ceil(target / années / 100)` pages.
    Les requêtes du test récent (`r:0`, `r:1`...) se répartissent sur les 12 derniers mois.
    """
    requests = []
    recent_start = now - timedelta(days=RECENT_DAYS)
    for index in range(recent_requests):
        fromdate, todate = _spread(recent_start, now, index)
        requests.append(Request(f"r:{index}", fromdate, todate))
    years = range(first_year, now.year + 1)
    per_year = math.ceil(target / len(years) / PAGE_SIZE)
    for index in range(per_year):
        for year in years:
            start = datetime(year, 1, 1, tzinfo=UTC)
            end = min(datetime(year + 1, 1, 1, tzinfo=UTC) - timedelta(seconds=1), now)
            fromdate, todate = _spread(start, end, index)
            requests.append(Request(f"y{year}:{index}", fromdate, todate))
    return requests


def _iso(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _post(question: dict) -> dict:
    """Garde l'identifiant, la date, le titre (entités HTML décodées) et les tags, rien d'autre."""
    return {
        "post_id": int(question["question_id"]),
        "date": _iso(question["creation_date"]),
        "title": html.unescape(question["title"]).strip(),
        "tags": [str(tag) for tag in question["tags"]],
    }


def _complete_lines(content: bytes) -> list[bytes]:
    """Les lignes terminées par `\n` ; une dernière ligne sans fin (écriture coupée) est ignorée."""
    return content.split(b"\n")[:-1]


def _records(lines: list[bytes], path: Path) -> list[dict]:
    """Les requêtes faites, lues dans les lignes du cache ; une ligne abîmée au milieu est une erreur."""
    try:
        return [json.loads(line) for line in lines]
    except ValueError as error:
        raise CollectError(f"{path} est abîmé au milieu ({error}) : restaurez-le ou supprimez-le") from None


def read_posts(cache_dir: str | Path, key_prefix: str = "") -> list[dict]:
    """Les posts du cache, sans doublon (le premier gagne), dans l'ordre où ils ont été reçus.

    `key_prefix` ne garde que les requêtes dont la clé commence par ce préfixe (`r:` : le test récent).
    """
    path = Path(cache_dir) / PAGES_FILE
    if not path.exists():
        return []
    posts: dict[int, dict] = {}
    for record in _records(_complete_lines(path.read_bytes()), path):
        if record["request"].startswith(key_prefix):
            for post in record["posts"]:
                posts.setdefault(post["post_id"], post)
    return list(posts.values())


def read_marker(state_path: str | Path) -> datetime:
    """Le repère « collecté jusqu'à » d'un `state.json` ; sans repère (état d'avant le mode
    incrémental), l'instant de départ. `OSError`, `ValueError` ou `KeyError` si le fichier est abîmé."""
    state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    return datetime.fromisoformat(state.get("collected_until") or state["anchor"])


def read_anchor(cache_dir: str | Path) -> str | None:
    """L'instant de départ de la collecte (ISO 8601, à la seconde, comme la date des posts), ou `None`
    si le dossier n'a pas d'état. Un post plus récent que lui a été collecté après le test récent figé."""
    path = Path(cache_dir) / STATE_FILE
    if not path.exists():
        return None
    try:
        return _iso(_epoch(datetime.fromisoformat(json.loads(path.read_text(encoding="utf-8"))["anchor"])))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CollectError(f"{path} est illisible : {error!r}") from None


def draw_recent_test(pool: list[dict], size: int, seed: int = DEFAULT_SEED) -> list[dict]:
    """Tire `size` posts au hasard (graine fixe) parmi tous ceux de `pool`, rendus par identifiant.

    Aucun filtre sur les tags (ADR-0017) : le test récent mesure un modèle sur les questions
    d'aujourd'hui, quels que soient les tags qu'il connaît.
    """
    ordered = sorted(pool, key=lambda post: post["post_id"])
    chosen = np.random.default_rng(seed).permutation(len(ordered))[:size]
    return [ordered[index] for index in sorted(chosen)]


def write_recent_test(path: Path, posts: list[dict]) -> None:
    """Écrit le test récent d'un coup (fichier temporaire puis remplacement) : il n'existe jamais à moitié."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(post, ensure_ascii=False) + "\n" for post in posts)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    os.replace(temporary, path)


def read_recent_test(path: str | Path) -> list[dict]:
    """Les posts du test récent figé (identifiant, date, titre, tags)."""
    try:
        lines = Path(path).read_bytes().decode("utf-8").split("\n")
        return [json.loads(line) for line in lines if line]
    except (OSError, ValueError) as error:
        raise CollectError(f"{path} est illisible : {error}") from None


class _Cache:
    """Le dossier de collecte : une ligne JSON par requête faite, et l'état (instant de départ, repère)."""

    def __init__(self, directory: Path, now: datetime):
        directory.mkdir(parents=True, exist_ok=True)
        self.pages = directory / PAGES_FILE
        self.state = directory / STATE_FILE
        content = self.pages.read_bytes() if self.pages.exists() else b""
        lines = _complete_lines(content)
        records = _records(lines, self.pages)
        self.done = {record["request"] for record in records}
        kept = sum(len(line) + 1 for line in lines)
        if kept < len(content):  # écriture coupée : on retire le morceau, la requête sera refaite
            with self.pages.open("r+b") as file:
                file.truncate(kept)
        self.anchor, self.backoff_until = now, None
        self.collected_until = now
        if self.state.exists():
            state = json.loads(self.state.read_text(encoding="utf-8"))
            self.anchor, self.backoff_until = datetime.fromisoformat(state["anchor"]), state["backoff_until"]
            self.collected_until = datetime.fromisoformat(state.get("collected_until") or state["anchor"])
        # Une page écrite dont le repère n'a pas été noté (arrêt entre les deux) compte quand même.
        for record in records:
            if "next" in record:
                self.collected_until = max(self.collected_until, datetime.fromtimestamp(record["next"], UTC))
        if not self.state.exists():
            self._write_state()

    def _write_state(self) -> None:
        state = {
            "anchor": self.anchor.isoformat(),
            "collected_until": self.collected_until.isoformat(),
            "backoff_until": self.backoff_until,
        }
        temporary = self.state.with_suffix(".tmp")
        temporary.write_bytes((json.dumps(state) + "\n").encode("utf-8"))
        os.replace(temporary, self.state)

    def set_backoff(self, until: float | None) -> None:
        """Note jusqu'à quand l'API demande d'attendre : une collecte relancée tout de suite le respecte."""
        if until != self.backoff_until:
            self.backoff_until = until
            self._write_state()

    def add(self, key: str, posts: list[dict], next_epoch: int | None = None) -> None:
        """Enregistre une requête faite. Avec `next_epoch` (mode incrémental), le repère avance ensuite."""
        record = {"request": key, "posts": posts}
        if next_epoch is not None:
            record["next"] = next_epoch
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.pages.open("ab") as file:
            file.write(line.encode("utf-8"))
        self.done.add(key)
        if next_epoch is not None:
            self.collected_until = max(self.collected_until, datetime.fromtimestamp(next_epoch, UTC))
            self._write_state()


def _redact(text: str, key: str | None) -> str:
    """Masque la clé API dans un message (l'API peut la répéter dans ses erreurs)."""
    for secret in {key, quote(key or "")} - {None, ""}:
        text = text.replace(secret, "***")
    return text


def _answer(response: httpx.Response, key: str | None) -> dict:
    """Le corps JSON d'une réponse, ou une `CollectError` qui n'écrit ni l'adresse ni la clé."""
    try:
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("objet JSON attendu")
    except ValueError:
        raise CollectError(
            f"réponse illisible de l'API (HTTP {response.status_code})", resumable=response.status_code >= 500
        ) from None
    if "error_id" in payload or response.status_code != 200:
        error_id = payload.get("error_id", response.status_code)
        detail = f"{error_id} {payload.get('error_name', '')} : {payload.get('error_message', '')}"
        message = f"l'API a refusé la requête ({detail.strip()})"
        if error_id == 502:
            message += " ; le quota du jour est peut-être épuisé : relancez plus tard, la collecte reprendra"
        raise CollectError(_redact(message, key), resumable=error_id in TRANSIENT_ERROR_IDS)
    return payload


def _get(client: httpx.Client, request: Request, key: str | None) -> dict:
    params = {
        "site": SITE,
        "sort": "creation",
        "order": "asc",
        "pagesize": PAGE_SIZE,
        "page": 1,
        "fromdate": request.fromdate,
        "todate": request.todate,
    }
    if key:
        params["key"] = key
    try:
        response = client.get(API_URL, params=params)
    except httpx.HTTPError as error:
        raise CollectError(f"l'API est injoignable ({type(error).__name__})", resumable=True) from None
    return _answer(response, key)


def _posts_of(payload: dict) -> list[dict]:
    try:
        return [_post(question) for question in payload["items"]]
    except (KeyError, TypeError, ValueError) as error:
        raise CollectError(f"réponse inattendue de l'API ({type(error).__name__} : {error})") from None


def _next_marker(payload: dict, fetched_from: int, horizon: int) -> int:
    """Où la page suivante commence : à la fin de la fenêtre si cette page ne l'a pas remplie, sinon à
    la date de sa dernière question (comprise : une autre question de la même seconde n'est pas perdue,
    les doublons se retirent à la lecture) ; toujours au moins une seconde plus loin."""
    items = payload["items"]
    if len(items) < PAGE_SIZE:
        return horizon
    last = max(int(question["creation_date"]) for question in items)
    return min(max(last, fetched_from + 1), horizon)


def collect(
    cache_dir: str | Path,
    *,
    key: str | None = None,
    target: int = DEFAULT_TARGET,
    recent_test_path: str | Path | None = None,
    recent_size: int = DEFAULT_RECENT_SIZE,
    max_requests: int | None = None,
    incremental: bool = False,
    stable_days: int = STABLE_DAYS,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> CollectReport:
    """Collecte les posts de `plan(now, target)` dans `cache_dir` et en rend le bilan.

    Reprend là où la collecte précédente s'est arrêtée : une requête déjà faite n'est pas refaite.
    S'arrête, sans erreur, quand l'API annonce un quota épuisé ou après `max_requests` requêtes ;
    attend le `backoff` demandé par l'API avant chaque requête suivante.

    Avec `recent_test_path`, tire le test récent une seule fois : `recent_size` posts au hasard parmi
    ceux des 12 derniers mois, écrits dans ce fichier une fois toutes ses requêtes faites. Si le
    fichier existe déjà, il n'est ni refait ni modifié, et aucune requête n'y est consacrée.

    Avec `incremental`, une fois le plan fait, collecte les questions posées depuis le repère
    « collecté jusqu'à » de `state.json` jusqu'à `now` moins `stable_days` jours (les tags se sont
    stabilisés), page après page : le repère n'avance que quand une page est enregistrée. Sans
    `incremental`, le repère ne bouge pas : la collecte reste figée à son instant de départ.
    """
    if target < 0:
        raise ValueError(f"target doit être positif (reçu {target})")
    if stable_days < 0:
        raise ValueError(f"stable_days doit être positif (reçu {stable_days})")
    # httpx écrit l'adresse de chaque requête, clé comprise, dans ses logs d'information.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    recent_path = Path(recent_test_path) if recent_test_path is not None else None
    draw = recent_path is not None and recent_size > 0 and not recent_path.exists()
    moment = now or datetime.now(UTC)
    cache = _Cache(Path(cache_dir), moment)
    recent_requests = math.ceil(recent_size * RECENT_OVERSAMPLE / PAGE_SIZE) if draw else 0
    planned = plan(cache.anchor, target, recent_requests)
    todo = [request for request in planned if request.key not in cache.done]
    horizon = _epoch(moment - timedelta(days=stable_days))

    def pending() -> bool:  # des pages incrémentales restent à demander
        return incremental and _epoch(cache.collected_until) < horizon

    made, stopped, quota_remaining = 0, None, None
    with httpx.Client(transport=transport, timeout=30.0) as client:

        def fetch(request: Request) -> dict:
            nonlocal made, quota_remaining
            wait = (cache.backoff_until or 0.0) - clock()
            if wait > 0:
                sleep(wait)
                cache.backoff_until = None  # attendu ; le fichier d'état sera mis à jour avec la réponse
            payload = _get(client, request, key)
            made += 1
            quota_remaining = payload.get("quota_remaining", quota_remaining)
            return payload

        def settle(payload: dict) -> None:
            cache.set_backoff(clock() + payload["backoff"] if payload.get("backoff") else None)

        def used_up() -> bool:
            return quota_remaining is not None and quota_remaining <= 0

        for request in todo:
            if max_requests is not None and made >= max_requests:
                stopped = "max_requests"
                break
            payload = fetch(request)
            cache.add(request.key, _posts_of(payload))
            settle(payload)
            if used_up() and (made < len(todo) or pending()):
                stopped = "quota"
                break
        if stopped is None:
            while pending():
                if max_requests is not None and made >= max_requests:
                    stopped = "max_requests"
                    break
                fetched_from = _epoch(cache.collected_until)
                request = Request(f"{INCREMENTAL_PREFIX}{fetched_from}", fetched_from, horizon)
                payload = fetch(request)
                posts = _posts_of(payload)
                try:
                    next_epoch = _next_marker(payload, fetched_from, horizon)
                except (KeyError, TypeError, ValueError) as error:
                    message = f"réponse inattendue de l'API ({type(error).__name__} : {error})"
                    raise CollectError(message) from None
                cache.add(request.key, posts, next_epoch)
                settle(payload)
                if used_up() and pending():
                    stopped = "quota"
                    break

    recent_test_new = False
    if draw and all(f"r:{index}" in cache.done for index in range(recent_requests)):
        recent = draw_recent_test(read_posts(cache_dir, "r:"), recent_size)
        if not recent:
            raise CollectError("aucun post récent collecté : test récent non tiré")
        write_recent_test(recent_path, recent)
        recent_test_new = True
    return CollectReport(
        requests=made,
        requests_left=len(todo) - min(made, len(todo)),
        posts=len(read_posts(cache_dir)),
        stopped=stopped,
        quota_remaining=quota_remaining,
        recent_test=len(read_recent_test(recent_path)) if recent_path and recent_path.exists() else 0,
        recent_test_new=recent_test_new,
        collected_until=cache.collected_until,
    )
