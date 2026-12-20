"""Collecte de posts par l'API Stack Exchange, contre une fausse API (transport HTTP simulé, sans réseau).

Seam : `stackexchange.collect(...)` (requêtes, reprise, quota, backoff, test récent figé) et
`stackexchange.read_posts(...)` (ce que la collecte a gardé). Tout est écrit dans `tmp_path`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime, timedelta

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


# --- collecte incrémentale : les questions posées après l'instant de départ ----------------------
#
# Le premier passage fige l'instant de départ (`anchor`) : les requêtes par année et le test récent
# s'arrêtent là. Avec `incremental=True`, la collecte avance ensuite un repère « collecté jusqu'à »
# (`collected_until` de `state.json`) jusqu'à maintenant moins `stable_days` jours (tags stabilisés).

LATER = NOW + timedelta(days=8)  # moins 7 jours : le jour qui suit l'instant de départ est à collecter
HORIZON = NOW + timedelta(days=1)
MINUTE = timedelta(minutes=1)
FULL_PAGE = 99  # la fausse API rend une question par minute : une page de 100 avance de 99 minutes
PAGES_FOR_A_DAY = 15  # 14 pages pleines, puis une page courte qui atteint la fin


def epoch(moment):
    return int(moment.timestamp())


def iso(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def state_of(tmp_path):
    return json.loads((tmp_path / "cache" / "state.json").read_text(encoding="utf-8"))


def marker_of(tmp_path):
    return datetime.fromisoformat(state_of(tmp_path)["collected_until"])


def years_done(tmp_path):
    """Un premier passage sans incrémental, tel que l'a fait la collecte jusqu'ici."""
    return run(tmp_path, FakeStackExchange(), target=300)


def incremental(tmp_path, api, **options):
    options.setdefault("now", LATER)
    options.setdefault("target", 300)
    return run(tmp_path, api, incremental=True, **options)


def test_the_marker_starts_at_the_starting_moment_of_the_collection(tmp_path):
    years_done(tmp_path)

    assert datetime.fromisoformat(state_of(tmp_path)["anchor"]) == NOW
    assert marker_of(tmp_path) == NOW


def test_an_incremental_run_collects_every_question_from_the_starting_moment_to_seven_days_ago(tmp_path):
    years_done(tmp_path)
    api = FakeStackExchange()

    report = incremental(tmp_path, api)

    assert len(api.calls) == report.requests == PAGES_FOR_A_DAY
    assert (api.calls[0]["fromdate"], api.calls[0]["todate"]) == (str(epoch(NOW)), str(epoch(HORIZON)))
    assert {call["todate"] for call in api.calls} == {str(epoch(HORIZON))}  # la fin ne bouge pas
    posts = stackexchange.read_posts(tmp_path / "cache", "i:")
    minutes = {iso(NOW + k * MINUTE) for k in range(24 * 60 + 1)}
    assert {post["date"] for post in posts} == minutes  # aucun trou entre deux pages
    assert (report.stopped, report.requests_left) == (None, 0)
    assert report.collected_until == marker_of(tmp_path) == HORIZON


def test_the_number_of_days_to_wait_for_the_tags_to_settle_is_an_option(tmp_path):
    years_done(tmp_path)
    api = FakeStackExchange()

    incremental(tmp_path, api, now=NOW + timedelta(days=3), stable_days=2)

    assert api.calls[0]["todate"] == str(epoch(NOW + timedelta(days=1)))


def test_nothing_is_collected_before_the_marker_is_seven_days_behind_now(tmp_path):
    years_done(tmp_path)
    api = FakeStackExchange()

    report = incremental(tmp_path, api, now=NOW + timedelta(days=6))

    assert api.calls == [] and report.requests == 0 and report.stopped is None
    assert marker_of(tmp_path) == NOW  # le repère ne recule ni n'avance


def test_without_the_incremental_mode_the_collection_stays_frozen_at_its_starting_moment(tmp_path):
    years_done(tmp_path)
    api = FakeStackExchange()

    report = run(tmp_path, api, target=300, now=LATER)

    assert api.calls == [] and report.requests == 0
    assert marker_of(tmp_path) == NOW


def test_the_first_run_of_an_incremental_collection_does_the_years_and_has_nothing_newer(tmp_path):
    api = FakeStackExchange()

    report = incremental(tmp_path, api, now=NOW)

    assert len(api.calls) == 3 and all(year_of(call) in (2010, 2011, 2012) for call in api.calls)
    assert report.stopped is None and marker_of(tmp_path) == NOW


def test_an_incremental_run_that_is_complete_does_nothing_when_run_again(tmp_path):
    years_done(tmp_path)
    incremental(tmp_path, FakeStackExchange())

    again = FakeStackExchange()
    report = incremental(tmp_path, again)

    assert again.calls == [] and report.requests == 0 and report.stopped is None
    assert marker_of(tmp_path) == HORIZON


def test_the_next_run_goes_on_from_the_marker(tmp_path):
    years_done(tmp_path)
    incremental(tmp_path, FakeStackExchange())
    api = FakeStackExchange()

    incremental(tmp_path, api, now=LATER + timedelta(days=1))  # un jour de plus à collecter

    assert api.calls[0]["fromdate"] == str(epoch(HORIZON))
    assert marker_of(tmp_path) == HORIZON + timedelta(days=1)


def test_the_incremental_requests_have_a_key_of_their_own(tmp_path):
    years_done(tmp_path)
    incremental(tmp_path, FakeStackExchange())

    lines = (tmp_path / "cache" / "pages.jsonl").read_text().splitlines()
    keys = [json.loads(line)["request"] for line in lines]

    assert [key for key in keys if not key.startswith("i:")] == [f"y{year}:0" for year in (2010, 2011, 2012)]
    assert len(keys) == 3 + PAGES_FOR_A_DAY
    assert all(re.fullmatch(r"i:\d+", key) for key in keys[3:]) and len(set(keys)) == len(keys)
    assert keys[3] == f"i:{epoch(NOW)}"


def test_the_marker_of_a_state_written_before_the_incremental_mode_is_its_starting_moment(tmp_path):
    years_done(tmp_path)
    state = tmp_path / "cache" / "state.json"
    state.write_text(json.dumps({"anchor": NOW.isoformat(), "backoff_until": None}) + "\n", encoding="utf-8")
    api = FakeStackExchange()

    incremental(tmp_path, api)

    assert api.calls[0]["fromdate"] == str(epoch(NOW))  # rien de l'ancien état n'est refait
    assert marker_of(tmp_path) == HORIZON
    assert datetime.fromisoformat(state_of(tmp_path)["anchor"]) == NOW


def test_an_old_marker_does_not_redo_the_years_that_are_done(tmp_path):
    years_done(tmp_path)
    api = FakeStackExchange()

    incremental(tmp_path, api)

    assert all(int(call["fromdate"]) >= epoch(NOW) for call in api.calls)  # aucune requête d'année
    assert len(stackexchange.read_posts(tmp_path / "cache")) == 300 + len(
        stackexchange.read_posts(tmp_path / "cache", "i:")
    )  # les deux collectes se lisent ensemble


def test_the_years_still_to_do_come_before_the_incremental_requests(tmp_path):
    run(tmp_path, FakeStackExchange(), target=600, max_requests=2)
    api = FakeStackExchange()

    report = incremental(tmp_path, api, target=600, max_requests=4)  # il reste 4 requêtes par année

    assert len(api.calls) == 4 and all(year_of(call) <= 2012 for call in api.calls)
    assert report.stopped == "max_requests"  # l'incrémental reste à faire : la collecte n'est pas complète
    assert marker_of(tmp_path) == NOW and not stackexchange.read_posts(tmp_path / "cache", "i:")
    api = FakeStackExchange()

    final = incremental(tmp_path, api, target=600)

    assert len(api.calls) == PAGES_FOR_A_DAY and final.stopped is None


def test_a_maximum_number_of_requests_stops_an_incremental_run_and_moves_the_marker_by_the_saved_pages(
    tmp_path,
):
    years_done(tmp_path)
    api = FakeStackExchange()

    report = incremental(tmp_path, api, max_requests=3)

    assert (report.requests, report.stopped) == (3, "max_requests")
    assert marker_of(tmp_path) == NOW + 3 * FULL_PAGE * MINUTE
    resumed = FakeStackExchange()

    final = incremental(tmp_path, resumed)

    assert resumed.calls[0]["fromdate"] == str(epoch(NOW + 3 * FULL_PAGE * MINUTE))
    assert len(api.calls) + len(resumed.calls) == PAGES_FOR_A_DAY
    assert final.stopped is None and marker_of(tmp_path) == HORIZON
    minutes = {iso(NOW + k * MINUTE) for k in range(24 * 60 + 1)}
    assert {p["date"] for p in stackexchange.read_posts(tmp_path / "cache", "i:")} == minutes


def test_a_used_up_quota_stops_an_incremental_run_and_it_resumes_later(tmp_path):
    years_done(tmp_path)
    api = FakeStackExchange(daily_quota=2)

    report = incremental(tmp_path, api)

    assert (report.stopped, report.requests, report.quota_remaining) == ("quota", 2, 0)
    assert len(api.calls) == 2 and marker_of(tmp_path) == NOW + 2 * FULL_PAGE * MINUTE
    tomorrow = FakeStackExchange()
    final = incremental(tmp_path, tomorrow)
    assert (len(tomorrow.calls), final.stopped) == (PAGES_FOR_A_DAY - 2, None)


def test_a_network_failure_keeps_the_pages_saved_and_the_marker_only_moves_past_them(tmp_path):
    years_done(tmp_path)
    broken = FakeStackExchange(fail_on={3})

    with pytest.raises(stackexchange.CollectError, match="injoignable") as error:
        incremental(tmp_path, broken)

    assert error.value.resumable
    assert marker_of(tmp_path) == NOW + 2 * FULL_PAGE * MINUTE
    resumed = FakeStackExchange()
    incremental(tmp_path, resumed)
    assert len(resumed.calls) == PAGES_FOR_A_DAY - 2
    assert resumed.calls[0]["fromdate"] == str(epoch(NOW + 2 * FULL_PAGE * MINUTE))


def test_a_refused_request_does_not_move_the_marker(tmp_path):
    years_done(tmp_path)

    with pytest.raises(stackexchange.CollectError, match="bad_parameter") as error:
        incremental(tmp_path, FakeStackExchange(refuse=(400, 400, "bad_parameter", "no")))

    assert not error.value.resumable
    assert marker_of(tmp_path) == NOW and not stackexchange.read_posts(tmp_path / "cache", "i:")


def test_a_page_saved_before_the_marker_was_written_is_not_asked_again(tmp_path):
    """L'arrêt entre l'écriture d'une page et celle de `state.json` ne fait pas refaire la page."""
    years_done(tmp_path)
    incremental(tmp_path, FakeStackExchange(), max_requests=2)
    state = tmp_path / "cache" / "state.json"
    behind = {**state_of(tmp_path), "collected_until": NOW.isoformat()}
    state.write_text(json.dumps(behind) + "\n", encoding="utf-8")
    api = FakeStackExchange()

    incremental(tmp_path, api)

    assert api.calls[0]["fromdate"] == str(epoch(NOW + 2 * FULL_PAGE * MINUTE))
    assert len(api.calls) == PAGES_FOR_A_DAY - 2
    assert marker_of(tmp_path) == HORIZON


def test_the_backoff_of_the_api_is_waited_between_incremental_requests_too(tmp_path):
    years_done(tmp_path)
    sleeps = []

    incremental(tmp_path, FakeStackExchange(backoffs={2: 7}), sleep=sleeps.append, clock=lambda: 1000.0)

    assert sleeps == [7]


def test_an_incremental_run_waits_for_the_backoff_a_previous_run_left(tmp_path):
    years_done(tmp_path)
    incremental(tmp_path, FakeStackExchange(backoffs={2: 10}), max_requests=2, clock=lambda: 1000.0)
    sleeps = []

    incremental(tmp_path, FakeStackExchange(), sleep=sleeps.append, clock=lambda: 1004.0)

    assert sleeps == [6.0]


def test_the_key_never_reaches_the_disk_during_an_incremental_run(tmp_path, caplog):
    secret = "S3CR3T-KEY-0123"
    caplog.set_level("INFO", logger="httpx")
    years_done(tmp_path)
    api = FakeStackExchange()

    incremental(tmp_path, api, key=secret, max_requests=4)

    assert {call["key"] for call in api.calls} == {secret}
    assert secret not in caplog.text
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()
    broken = FakeStackExchange(daily_quota=0, echo_key_in_errors=True)
    with pytest.raises(stackexchange.CollectError) as error:
        incremental(tmp_path, broken, key=secret)
    assert secret not in str(error.value)


def test_a_page_with_no_question_moves_the_marker_to_the_end(tmp_path):
    years_done(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [], "has_more": False, "quota_remaining": 50})

    stackexchange.collect(
        tmp_path / "cache",
        target=300,
        incremental=True,
        transport=httpx.MockTransport(handler),
        now=LATER,
    )

    assert marker_of(tmp_path) == HORIZON


def test_pages_that_all_end_in_the_same_second_still_move_the_marker_forward(tmp_path):
    years_done(tmp_path)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(int(request.url.params["fromdate"]))
        created = int(request.url.params["fromdate"])  # 100 questions dans la même seconde
        items = [{"question_id": created * 1000 + i, "creation_date": created, "title": "T", "tags": ["a"]}
                 for i in range(100)]  # fmt: skip
        return httpx.Response(200, json={"items": items, "has_more": True, "quota_remaining": 50})

    stackexchange.collect(
        tmp_path / "cache",
        target=300,
        incremental=True,
        max_requests=3,
        transport=httpx.MockTransport(handler),
        now=LATER,
    )

    assert seen == sorted(set(seen)) and len(seen) == 3  # le repère avance d'au moins une seconde


def test_the_marker_and_the_starting_moment_are_readable_from_the_cache(tmp_path):
    assert stackexchange.read_anchor(tmp_path / "nothing") is None
    years_done(tmp_path)

    assert stackexchange.read_anchor(tmp_path / "cache") == iso(NOW)
    assert stackexchange.read_marker(tmp_path / "cache" / "state.json") == NOW


def test_posts_of_the_incremental_requests_are_found_by_their_key_prefix(tmp_path):
    years_done(tmp_path)
    incremental(tmp_path, FakeStackExchange(), max_requests=2)

    new = stackexchange.read_posts(tmp_path / "cache", "i:")
    everything = stackexchange.read_posts(tmp_path / "cache")

    assert len(new) == 200
    assert {post["post_id"] for post in new} < {post["post_id"] for post in everything}
