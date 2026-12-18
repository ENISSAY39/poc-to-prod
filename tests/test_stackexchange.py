"""Collecte de posts par l'API Stack Exchange, contre une fausse API (transport HTTP simulé, sans réseau).

Seam : `stackexchange.collect(...)` (requêtes, reprise, quota, backoff, test récent figé) et
`stackexchange.read_posts(...)` (ce que la collecte a gardé). Tout est écrit dans `tmp_path`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime

import httpx
import pytest
from fake_stackexchange import FakeStackExchange

from tag_suggest import stackexchange

NOW = datetime(2012, 6, 15, 12, 0, tzinfo=UTC)  # 2010, 2011 et 2012 : trois années à couvrir


def run(tmp_path, api, **options):
    options.setdefault("now", NOW)
    options.setdefault("sleep", lambda seconds: None)
    return stackexchange.collect(tmp_path / "cache", transport=api.transport, **options)


def year_of(call):
    return datetime.fromtimestamp(int(call["fromdate"]), UTC).year


# --- ce qui est gardé -----------------------------------------------------------------------


def test_only_identifier_date_title_and_tags_are_kept(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        question = {
            "question_id": 2_000_001,
            "creation_date": 1262304018,  # 2010-01-01 00:00:18 UTC
            "title": "Why does &lt;div&gt; wrap &amp; &quot;break&quot; in C#? It&#39;s odd",
            "tags": ["c#", "null"],
            "owner": {"display_name": "Some Author", "user_id": 42},
            "link": "https://stackoverflow.com/q/1",
            "score": 7,
        }
        return httpx.Response(200, json={"items": [question], "has_more": True, "quota_remaining": 9})

    stackexchange.collect(
        tmp_path / "cache", transport=httpx.MockTransport(handler), target=1, now=NOW, sleep=lambda s: None
    )

    posts = stackexchange.read_posts(tmp_path / "cache")
    assert posts == [
        {
            "post_id": 2_000_001,
            "date": "2010-01-01T00:00:18Z",
            "title": 'Why does <div> wrap & "break" in C#? It\'s odd',  # entités HTML décodées
            "tags": ["c#", "null"],
        }
    ]
    everything = b"".join(path.read_bytes() for path in (tmp_path / "cache").iterdir())
    for author_data in (b"Some Author", b"owner", b"stackoverflow.com", b'"score"'):
        assert author_data not in everything


def test_questions_of_stackoverflow_are_asked_in_creation_order_with_the_largest_page(tmp_path):
    api = FakeStackExchange()

    run(tmp_path, api, target=300)

    for call in api.calls:
        assert (call["site"], call["sort"], call["order"], call["pagesize"]) == (
            "stackoverflow",
            "creation",
            "asc",
            "100",
        )
    assert all("key" not in call for call in api.calls)  # sans clé : le quota réduit de l'API


def test_the_key_is_sent_when_given(tmp_path):
    api = FakeStackExchange()

    run(tmp_path, api, target=300, key="my-secret-key")

    assert {call["key"] for call in api.calls} == {"my-secret-key"}


# --- volume et répartition par année --------------------------------------------------------


def test_every_year_since_2010_gets_the_same_number_of_requests(tmp_path):
    api = FakeStackExchange()

    report = run(tmp_path, api, target=600)  # 2 pages de 100 par année, pour 3 années

    assert Counter(year_of(call) for call in api.calls) == {2010: 2, 2011: 2, 2012: 2}
    assert report.requests == 6
    posts = stackexchange.read_posts(tmp_path / "cache")
    assert Counter(int(post["date"][:4]) for post in posts) == {2010: 200, 2011: 200, 2012: 200}


def test_the_requests_of_a_year_start_at_different_moments_of_that_year(tmp_path):
    api = FakeStackExchange()

    run(tmp_path, api, target=3000)  # 10 pages par année

    starts = [int(call["fromdate"]) for call in api.calls if year_of(call) == 2011]
    assert len(set(starts)) == 10
    january_1, december_31 = int(datetime(2011, 1, 1, tzinfo=UTC).timestamp()), int(
        datetime(2012, 1, 1, tzinfo=UTC).timestamp()
    )
    assert all(january_1 <= start < december_31 for start in starts)
    # Bien répartis : au moins un dans chaque quart de l'année.
    quarter = (december_31 - january_1) / 4
    assert {int((start - january_1) // quarter) for start in starts} == {0, 1, 2, 3}


def test_the_current_year_is_asked_only_up_to_now(tmp_path):
    api = FakeStackExchange()

    run(tmp_path, api, target=3000)

    assert max(int(call["todate"]) for call in api.calls if year_of(call) == 2012) <= NOW.timestamp()


def test_the_default_target_is_about_50000_posts(tmp_path):
    api = FakeStackExchange()
    now = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)  # 2010 à 2026 : 17 années

    report = run(tmp_path, api, now=now, key="a-key")  # sans clé, le quota du jour s'arrêterait à 300

    assert report.requests == 17 * 30  # ceil(50 000 / 17 / 100) pages par année
    posts = stackexchange.read_posts(tmp_path / "cache")
    assert 50_000 <= len(posts) <= 51_000
    assert Counter(year_of(call) for call in api.calls) == {year: 30 for year in range(2010, 2027)}


def test_a_larger_target_asks_for_more_requests(tmp_path):
    small, large = FakeStackExchange(), FakeStackExchange()

    run(tmp_path / "a", small, target=300)
    run(tmp_path / "b", large, target=3000)

    assert (len(small.calls), len(large.calls)) == (3, 30)


def test_the_cache_is_json_lines_written_under_the_given_folder(tmp_path):
    run(tmp_path, FakeStackExchange(), target=300)

    names = sorted(path.name for path in (tmp_path / "cache").iterdir())
    assert "pages.jsonl" in names
    lines = (tmp_path / "cache" / "pages.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert all(set(json.loads(line)) == {"request", "posts"} for line in lines)
    assert re.fullmatch(r"y2010:\d+", json.loads(lines[0])["request"])


def test_a_negative_target_is_refused(tmp_path):
    with pytest.raises(ValueError, match="target"):
        run(tmp_path, FakeStackExchange(), target=-1)


# --- reprise ---------------------------------------------------------------------------------


def starts(api, first=0, last=None):
    return sorted(int(call["fromdate"]) for call in api.calls[first:last])


def test_an_interrupted_collection_resumes_without_repeating_requests(tmp_path):
    broken = FakeStackExchange(fail_on={4})  # la panne arrive à la 4e requête
    with pytest.raises(stackexchange.CollectError, match="injoignable"):
        run(tmp_path, broken, target=600)  # 6 requêtes au total
    assert len(stackexchange.read_posts(tmp_path / "cache")) == 300  # 3 requêtes sauvées

    resumed = FakeStackExchange()
    report = run(tmp_path, resumed, target=600)

    assert report.requests == 3
    assert report.posts == 600
    reference = FakeStackExchange()
    run(tmp_path / "reference", reference, target=600)
    assert sorted(starts(broken, last=3) + starts(resumed)) == starts(reference)  # rien n'est refait


def test_a_finished_collection_does_nothing_when_run_again(tmp_path):
    run(tmp_path, FakeStackExchange(), target=600)

    again = FakeStackExchange()
    report = run(tmp_path, again, target=600)

    assert again.calls == []
    assert report.requests == 0
    assert report.posts == 600


def test_resuming_another_day_keeps_the_same_windows(tmp_path):
    first = FakeStackExchange()
    run(tmp_path, first, target=600, max_requests=3)

    second = FakeStackExchange()
    run(tmp_path, second, target=600, now=datetime(2012, 6, 17, 8, 0, tzinfo=UTC))

    reference = FakeStackExchange()
    run(tmp_path / "reference", reference, target=600)
    assert sorted(starts(first) + starts(second)) == starts(reference)


def test_a_maximum_number_of_requests_stops_the_run_and_the_next_one_goes_on(tmp_path):
    api = FakeStackExchange()

    report = run(tmp_path, api, target=600, max_requests=4)

    assert len(api.calls) == report.requests == 4
    assert (report.stopped, report.requests_left) == ("max_requests", 2)
    again = FakeStackExchange()
    final = run(tmp_path, again, target=600)
    assert (len(again.calls), final.stopped, final.requests_left) == (2, None, 0)


def test_a_write_cut_in_the_middle_of_a_line_is_repaired_and_its_request_redone(tmp_path):
    run(tmp_path, FakeStackExchange(), target=600, max_requests=4)
    pages = tmp_path / "cache" / "pages.jsonl"
    complete = pages.read_bytes()
    # Une coupure en pleine écriture.
    pages.write_bytes(complete + b'{"request": "y2012:1", "posts": [{"post_id": 5, "da')
    assert len(stackexchange.read_posts(tmp_path / "cache")) == 400  # la ligne coupée est ignorée

    resumed = FakeStackExchange()
    report = run(tmp_path, resumed, target=600)

    assert len(resumed.calls) == 2
    assert report.posts == 600
    assert pages.read_bytes().startswith(complete)
    assert all(json.loads(line) for line in pages.read_text(encoding="utf-8").splitlines())  # tout est valide


# --- quota, backoff, erreurs de l'API --------------------------------------------------------


def test_without_a_key_the_collection_stops_when_the_quota_is_used_up_and_resumes_later(tmp_path):
    api = FakeStackExchange(daily_quota=4)  # sans clé, l'API rend `quota_remaining` : 3, 2, 1, 0

    report = run(tmp_path, api, target=600)

    assert len(api.calls) == 4  # pas de 5e requête une fois le quota à 0
    assert (report.stopped, report.requests, report.requests_left) == ("quota", 4, 2)
    assert report.quota_remaining == 0
    tomorrow = FakeStackExchange()
    final = run(tmp_path, tomorrow, target=600)
    assert (len(tomorrow.calls), final.stopped, final.posts) == (2, None, 600)


def test_a_refusal_of_the_api_stops_the_collection_and_keeps_what_was_done(tmp_path):
    api = FakeStackExchange(daily_quota=2)
    api.calls.extend([{}, {}])  # le quota a déjà été consommé par d'autres requêtes de la même adresse

    with pytest.raises(stackexchange.CollectError, match="502.*no more quota available"):
        run(tmp_path, api, target=600)

    assert len(api.calls) == 3
    assert stackexchange.read_posts(tmp_path / "cache") == []


def test_an_answer_that_is_not_the_expected_json_stops_the_collection(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="<html>Internal Server Error</html>")

    with pytest.raises(stackexchange.CollectError, match="HTTP 500"):
        stackexchange.collect(tmp_path / "cache", transport=httpx.MockTransport(handler), target=1, now=NOW)

    def odd_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [{"question_id": 1}], "has_more": False})

    with pytest.raises(stackexchange.CollectError, match="inattendue"):
        stackexchange.collect(
            tmp_path / "cache", transport=httpx.MockTransport(odd_handler), target=1, now=NOW
        )
    assert stackexchange.read_posts(tmp_path / "cache") == []


def test_the_backoff_of_the_api_is_waited_before_the_next_request(tmp_path):
    api = FakeStackExchange(backoffs={2: 7})
    sleeps = []

    run(tmp_path, api, target=600, sleep=sleeps.append, clock=lambda: 1000.0)

    assert sleeps == [7]  # une seule fois, après la 2e réponse, avant la 3e requête
    assert len(api.calls) == 6


def test_the_backoff_is_not_waited_after_the_last_request(tmp_path):
    api = FakeStackExchange(backoffs={6: 30})
    sleeps = []

    run(tmp_path, api, target=600, sleep=sleeps.append, clock=lambda: 1000.0)

    assert sleeps == []


def test_a_backoff_still_running_is_waited_by_the_next_run(tmp_path):
    api = FakeStackExchange(backoffs={2: 10})
    run(tmp_path, api, target=600, max_requests=2, clock=lambda: 1000.0)  # fin de run en plein backoff

    sleeps = []
    run(tmp_path, FakeStackExchange(), target=600, sleep=sleeps.append, clock=lambda: 1004.0)

    assert sleeps == [6.0]  # le reste du backoff, 10 s - 4 s écoulées


def test_the_key_never_reaches_the_disk_the_logs_or_the_error_messages(tmp_path, caplog):
    secret = "S3CR3T-KEY-0123"
    caplog.set_level("INFO", logger="httpx")
    ok = FakeStackExchange(backoffs={1: 1})
    run(tmp_path / "a", ok, target=300, key=secret)
    broken = FakeStackExchange(daily_quota=0, echo_key_in_errors=True)

    with pytest.raises(stackexchange.CollectError) as error:
        run(tmp_path / "b", broken, target=300, key=secret)

    assert all(call["key"] == secret for call in ok.calls)  # la clé est bien envoyée à l'API...
    assert secret not in str(error.value)  # ... mais l'erreur de l'API qui la répète est masquée
    assert secret not in caplog.text
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()


# --- test récent figé ------------------------------------------------------------------------

YEAR = 365 * 24 * 3600


def freeze(tmp_path, api, **options):
    options.setdefault("recent_test_path", tmp_path / "recent_test.jsonl")
    options.setdefault("target", 0)  # seulement le test récent
    return run(tmp_path, api, **options)


def test_the_recent_test_is_drawn_from_the_last_12_months(tmp_path):
    api = FakeStackExchange()

    report = freeze(tmp_path, api, recent_size=50)

    recent = stackexchange.read_recent_test(tmp_path / "recent_test.jsonl")
    assert len(recent) == len({post["post_id"] for post in recent}) == 50
    assert set(recent[0]) == {"post_id", "date", "title", "tags"}
    dates = [datetime.fromisoformat(post["date"]) for post in recent]
    assert all(NOW.timestamp() - YEAR <= date.timestamp() <= NOW.timestamp() for date in dates)
    assert report.recent_test == 50


def test_the_recent_test_requests_are_spread_over_the_last_12_months(tmp_path):
    api = FakeStackExchange()

    # 20 requêtes : le double de 1 000 posts, pour tirer au hasard parmi eux.
    freeze(tmp_path, api, recent_size=1000)

    assert len(api.calls) == 20
    starts = sorted(int(call["fromdate"]) - (NOW.timestamp() - YEAR) for call in api.calls)
    assert starts[0] >= 0 and starts[-1] < YEAR
    assert {int(start // (YEAR / 4)) for start in starts} == {0, 1, 2, 3}


def test_the_recent_test_is_drawn_only_once(tmp_path):
    freeze(tmp_path, FakeStackExchange(), recent_size=50)
    path = tmp_path / "recent_test.jsonl"
    frozen = path.read_bytes()

    other = FakeStackExchange(tags=[["java"]])
    report = freeze(tmp_path, other, recent_size=50, now=datetime(2012, 9, 1, tzinfo=UTC))
    report_with_years = run(
        tmp_path,
        FakeStackExchange(tags=[["java"]]),
        target=300,
        recent_test_path=path,
        recent_size=50,
    )

    assert other.calls == []  # pas même une requête pour le test récent
    assert path.read_bytes() == frozen
    assert (report.recent_test, report_with_years.recent_test) == (50, 50)


def test_the_same_posts_always_give_the_same_recent_test(tmp_path):
    freeze(tmp_path / "a", FakeStackExchange(), recent_size=50)
    freeze(tmp_path / "b", FakeStackExchange(), recent_size=50)

    first = (tmp_path / "a" / "recent_test.jsonl").read_bytes()
    assert first == (tmp_path / "b" / "recent_test.jsonl").read_bytes()


def test_the_recent_test_is_asked_first_and_waits_for_all_its_requests(tmp_path):
    api = FakeStackExchange()

    report = freeze(tmp_path, api, recent_size=1000, max_requests=5)

    # 5 requêtes sur 20 : pas de tirage sur un échantillon partiel.
    assert not (tmp_path / "recent_test.jsonl").exists()
    assert report.recent_test == 0 and report.stopped == "max_requests"
    resumed = FakeStackExchange()
    final = freeze(tmp_path, resumed, recent_size=1000)
    assert len(resumed.calls) == 15  # la reprise ne refait pas les 5 premières
    assert final.recent_test == 1000


def test_a_collection_with_years_asks_the_recent_test_before_the_years(tmp_path):
    api = FakeStackExchange()

    run(tmp_path, api, target=300, recent_test_path=tmp_path / "recent_test.jsonl", recent_size=50,
        max_requests=1)  # fmt: skip

    assert int(api.calls[0]["fromdate"]) >= NOW.timestamp() - YEAR


def test_posts_collected_for_the_recent_test_but_not_drawn_stay_in_the_cache(tmp_path):
    freeze(tmp_path, FakeStackExchange(), recent_size=50)

    cached = {post["post_id"] for post in stackexchange.read_posts(tmp_path / "cache")}
    drawn = {post["post_id"] for post in stackexchange.read_recent_test(tmp_path / "recent_test.jsonl")}
    assert len(cached) == 100 and drawn < cached


def test_the_recent_test_is_drawn_whatever_the_tags_of_the_posts(tmp_path):
    api = FakeStackExchange(tags=[["rust"], ["a-tag-nobody-knows"]])

    freeze(tmp_path, api, recent_size=50)

    recent = stackexchange.read_recent_test(tmp_path / "recent_test.jsonl")
    assert len(recent) == 50
    assert {tag for post in recent for tag in post["tags"]} == {"rust", "a-tag-nobody-knows"}


def test_the_draw_has_no_tag_bias():
    """Autant de chances pour un post au tag rare que pour un post au tag courant (ADR-0017)."""
    pool = [{"post_id": i, "tags": ["python"] if i % 4 else ["rare"]} for i in range(400)]

    drawn = stackexchange.draw_recent_test(pool, size=200)

    assert [post["post_id"] for post in drawn] == sorted(post["post_id"] for post in drawn)
    assert 35 <= sum(post["tags"] == ["rare"] for post in drawn) <= 65  # 100 sur 400, donc environ 50


def test_a_recent_test_can_be_drawn_again_from_the_cache_without_any_request(tmp_path):
    freeze(tmp_path, FakeStackExchange(), recent_size=50)
    again = tmp_path / "other_recent_test.jsonl"
    api = FakeStackExchange()

    report = freeze(tmp_path, api, recent_size=50, recent_test_path=again, max_requests=0)

    assert api.calls == []
    assert report.stopped is None and report.recent_test_new
    assert again.read_bytes() == (tmp_path / "recent_test.jsonl").read_bytes()  # même cache, même tirage


def test_a_recent_pool_too_small_gives_a_smaller_recent_test(tmp_path):
    pool = [{"post_id": i, "tags": ["a"]} for i in range(25)]

    assert len(stackexchange.draw_recent_test(pool, size=50)) == 25  # tout ; la commande le signale


def test_recent_requests_that_give_no_post_are_an_error(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [], "has_more": False, "quota_remaining": 100})

    with pytest.raises(stackexchange.CollectError, match="test récent non tiré"):
        stackexchange.collect(
            tmp_path / "cache",
            target=0,
            recent_test_path=tmp_path / "recent_test.jsonl",
            recent_size=50,
            transport=httpx.MockTransport(handler),
            now=NOW,
        )

    assert not (tmp_path / "recent_test.jsonl").exists()


def test_without_a_recent_test_path_no_recent_request_is_made(tmp_path):
    api = FakeStackExchange()

    report = run(tmp_path, api, target=300)

    assert len(api.calls) == 3
    assert report.recent_test == 0


def test_a_cache_damaged_in_the_middle_is_an_error_not_a_silent_loss(tmp_path):
    run(tmp_path, FakeStackExchange(), target=600, max_requests=3)
    pages = tmp_path / "cache" / "pages.jsonl"
    lines = pages.read_bytes().split(b"\n")
    pages.write_bytes(b"\n".join([lines[0], b"{not json", *lines[2:]]))

    with pytest.raises(stackexchange.CollectError, match="pages.jsonl"):
        run(tmp_path, FakeStackExchange(), target=600)
    with pytest.raises(stackexchange.CollectError, match="pages.jsonl"):
        stackexchange.read_posts(tmp_path / "cache")
