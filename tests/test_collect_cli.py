"""`tag-suggest-collect` : de bout en bout contre une fausse API, dans `tmp_path`, sans réseau ni clé."""

from __future__ import annotations

import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fake_stackexchange import FakeStackExchange

from tag_suggest import stackexchange
from tag_suggest.cli import collect as collect_cli

NOW = datetime(2012, 6, 15, 12, 0, tzinfo=UTC)
SECRET = "S3CR3T-KEY-0123"


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("STACKEXCHANGE_KEY", raising=False)


@pytest.fixture
def folders(tmp_path):
    return {"cache": tmp_path / "cache", "recent": tmp_path / "recent.jsonl"}


def run(folders, api, *extra, **options):
    collect_cli.main(
        [
            "--cache-dir", str(folders["cache"]),
            "--recent-test", str(folders["recent"]),
            *extra,
        ],
        transport=api.transport,
        now=NOW,
        sleep=lambda seconds: None,
        **options,
    )  # fmt: skip


def test_collects_the_posts_and_freezes_a_recent_test_of_all_the_recent_posts(folders, capsys):
    api = FakeStackExchange()

    run(folders, api, "--target", "600", "--recent-size", "40")

    assert len(api.calls) == 6 + 1  # 3 années à 2 pages, plus 80 posts récents demandés
    recent = stackexchange.read_recent_test(folders["recent"])
    assert len(recent) == 40
    assert any(post["tags"] == ["rust"] for post in recent)  # aucun filtre sur les tags (ADR-0017)
    assert "Test récent figé : 40 posts" in capsys.readouterr().out


def test_the_key_is_read_from_the_environment_and_never_printed(folders, monkeypatch, capsys):
    monkeypatch.setenv("STACKEXCHANGE_KEY", SECRET)
    api = FakeStackExchange()

    run(folders, api, "--target", "300", "--recent-size", "0")

    assert {call["key"] for call in api.calls} == {SECRET}
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    assert "Clé API" in captured.out
    for path in folders["cache"].iterdir():
        assert SECRET.encode() not in path.read_bytes()


def test_without_a_key_it_works_and_says_the_quota_is_reduced(folders, capsys):
    api = FakeStackExchange()

    run(folders, api, "--target", "300", "--recent-size", "0")

    assert all("key" not in call for call in api.calls)
    assert "300 requêtes par jour" in capsys.readouterr().out


def test_a_blank_key_counts_as_no_key(folders, monkeypatch):
    monkeypatch.setenv("STACKEXCHANGE_KEY", "   ")
    api = FakeStackExchange()

    run(folders, api, "--target", "300", "--recent-size", "0")

    assert all("key" not in call for call in api.calls)


def exit_of(folders, api, *extra):
    """Le code de sortie de la commande (celle d'une collecte qui tourne sans surveillance)."""
    with pytest.raises(SystemExit) as exit_:
        run(folders, api, *extra)
    return exit_.value.code


def test_a_complete_collection_exits_with_code_0(folders):
    run(folders, FakeStackExchange(), "--target", "300", "--recent-size", "0")  # rend la main : code 0


def test_a_used_up_quota_exits_with_the_resume_code_and_says_to_run_again(folders, capsys):
    api = FakeStackExchange(daily_quota=2)

    code = exit_of(folders, api, "--target", "600", "--recent-size", "0")

    assert code == collect_cli.EXIT_RESUME == 3
    captured = capsys.readouterr()
    assert "quota" in captured.err.lower() and "relancez" in captured.err
    assert "2 requêtes" in captured.out  # le bilan est affiché avant
    resumed = FakeStackExchange()
    run(folders, resumed, "--target", "600", "--recent-size", "0")  # le lendemain
    assert len(resumed.calls) == 4  # les 2 premières requêtes ne sont pas refaites


def test_an_unreachable_api_exits_with_the_resume_code(folders, capsys):
    api = FakeStackExchange(fail_on={2})

    code = exit_of(folders, api, "--target", "300", "--recent-size", "0")

    assert code == collect_cli.EXIT_RESUME
    assert "injoignable" in capsys.readouterr().err
    resumed = FakeStackExchange()
    run(folders, resumed, "--target", "300", "--recent-size", "0")
    assert len(resumed.calls) == 2  # la requête réussie avant la panne n'est pas refaite


def test_an_api_that_is_temporarily_unavailable_exits_with_the_resume_code(folders, capsys):
    code = exit_of(folders, FakeStackExchange(unavailable_on={1}), "--target", "300", "--recent-size", "0")

    assert code == collect_cli.EXIT_RESUME
    assert "HTTP 503" in capsys.readouterr().err


def test_a_refusal_of_the_api_that_waiting_will_not_fix_exits_with_the_error_code(folders, capsys):
    api = FakeStackExchange(refuse=(400, 400, "bad_parameter", "key is not valid"))

    code = exit_of(folders, api, "--target", "300", "--recent-size", "0")

    assert code == collect_cli.EXIT_ERROR == 1
    assert "bad_parameter" in capsys.readouterr().err
    assert len(api.calls) == 1  # pas de requête de plus après un refus


def test_an_answer_that_is_not_understood_exits_with_the_error_code(folders, capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [{"question_id": 1}], "has_more": False})

    with pytest.raises(SystemExit) as exit_:
        collect_cli.main(
            ["--cache-dir", str(folders["cache"]), "--recent-size", "0", "--target", "300"],
            transport=httpx.MockTransport(handler),
            now=NOW,
        )

    assert exit_.value.code == collect_cli.EXIT_ERROR
    assert "inattendue" in capsys.readouterr().err


def test_a_cache_that_cannot_be_written_exits_with_the_error_code(folders, capsys):
    folders["cache"].write_text("un fichier à la place du dossier", encoding="utf-8")

    code = exit_of(folders, FakeStackExchange(), "--target", "300", "--recent-size", "0")

    assert code == collect_cli.EXIT_ERROR
    assert "cache" in capsys.readouterr().err


def test_a_damaged_cache_exits_with_the_error_code(folders, capsys):
    folders["cache"].mkdir()
    (folders["cache"] / "pages.jsonl").write_bytes(b"{not json\n{}\n")

    code = exit_of(folders, FakeStackExchange(), "--target", "300", "--recent-size", "0")

    assert code == collect_cli.EXIT_ERROR
    assert "pages.jsonl" in capsys.readouterr().err


def test_an_interruption_with_ctrl_c_exits_with_the_resume_code_and_keeps_what_was_done(folders, capsys):
    api = FakeStackExchange(interrupt_on={3})

    code = exit_of(folders, api, "--target", "600", "--recent-size", "0")

    assert code == collect_cli.EXIT_RESUME
    assert "relancez" in capsys.readouterr().err
    resumed = FakeStackExchange()
    run(folders, resumed, "--target", "600", "--recent-size", "0")
    assert len(resumed.calls) == 4  # 2 requêtes sauvées sur 6


def test_a_maximum_number_of_requests_is_an_option_and_the_rest_is_left_to_resume(folders, capsys):
    api = FakeStackExchange()

    code = exit_of(folders, api, "--target", "600", "--recent-size", "0", "--max-requests", "2")

    assert len(api.calls) == 2
    assert code == collect_cli.EXIT_RESUME  # tout n'est pas fait : le code ne dit « complet » qu'à la fin
    assert "2 requêtes" in capsys.readouterr().out


def test_the_command_never_asks_a_question(folders, monkeypatch):
    def refuse_to_ask(*args, **kwargs):
        raise AssertionError("la collecte ne doit rien demander")

    monkeypatch.setattr("builtins.input", refuse_to_ask)
    monkeypatch.setattr("sys.stdin", None)

    run(folders, FakeStackExchange(), "--target", "300", "--recent-size", "20")


def test_the_resume_state_is_one_folder_that_can_be_moved_or_cached(folders, tmp_path):
    exit_of(folders, FakeStackExchange(daily_quota=3), "--target", "600", "--recent-size", "0")
    assert sorted(path.name for path in folders["cache"].iterdir()) == ["pages.jsonl", "state.json"]
    restored = tmp_path / "restored-by-a-workflow-cache"
    shutil.copytree(folders["cache"], restored)  # le dossier seul : rien d'autre à restaurer

    api = FakeStackExchange()
    collect_cli.main(
        ["--cache-dir", str(restored), "--recent-size", "0", "--target", "600"],
        transport=api.transport,
        now=NOW + timedelta(days=1),
        sleep=lambda seconds: None,
    )

    assert len(api.calls) == 3  # 3 requêtes sur 6 avaient été faites


def test_a_recent_test_already_frozen_is_left_alone(folders, capsys):
    run(folders, FakeStackExchange(), "--target", "0", "--recent-size", "20")
    frozen = folders["recent"].read_bytes()
    api = FakeStackExchange()

    run(folders, api, "--target", "300", "--recent-size", "20")

    assert folders["recent"].read_bytes() == frozen
    assert len(api.calls) == 3  # seulement les années
    assert "déjà figé" in capsys.readouterr().out


def test_without_requests_left_a_missing_recent_test_is_drawn_from_the_cache(folders, capsys):
    run(folders, FakeStackExchange(), "--target", "300", "--recent-size", "20")
    folders["recent"].unlink()
    api = FakeStackExchange()

    run(folders, api, "--target", "300", "--recent-size", "20", "--max-requests", "0")

    assert api.calls == []  # tout vient du cache
    assert len(stackexchange.read_recent_test(folders["recent"])) == 20


def test_a_pool_too_small_for_the_recent_test_is_reported(folders, capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        question = {"creation_date": 1330000000, "title": "A title", "tags": ["rust"]}
        items = [{**question, "question_id": i} for i in range(1, 26)]
        return httpx.Response(200, json={"items": items, "has_more": False, "quota_remaining": 100})

    collect_cli.main(
        ["--cache-dir", str(folders["cache"]), "--recent-test", str(folders["recent"]), "--target", "0",
         "--recent-size", "40"],
        transport=httpx.MockTransport(handler),
        now=NOW,
        sleep=lambda seconds: None,
    )  # fmt: skip

    assert "25 posts sur 40" in capsys.readouterr().out


# --- collecte incrémentale (`--incremental`) -------------------------------------------------------

LATER = NOW + timedelta(days=8)  # l'instant de départ + 1 jour, plus les 7 jours de tags à stabiliser
INCREMENTAL = ["--target", "300", "--recent-size", "0"]
PAGES_FOR_A_DAY = 15


def run_later(folders, api, *extra, now=LATER):
    collect_cli.main(
        ["--cache-dir", str(folders["cache"]), "--recent-test", str(folders["recent"]), *extra],
        transport=api.transport,
        now=now,
        sleep=lambda seconds: None,
    )


def exit_later(folders, api, *extra):
    with pytest.raises(SystemExit) as exit_:
        run_later(folders, api, *extra)
    return exit_.value.code


@pytest.fixture
def years_done(folders):
    run(folders, FakeStackExchange(), *INCREMENTAL)


def test_the_incremental_option_collects_the_questions_posted_since_the_starting_moment(
    folders, years_done, capsys
):
    api = FakeStackExchange()

    run_later(folders, api, *INCREMENTAL, "--incremental")  # complète : rend la main, code 0

    assert len(api.calls) == PAGES_FOR_A_DAY
    assert "2012-06-16T12:00:00Z" in capsys.readouterr().out  # jusqu'où la collecte est allée
    assert stackexchange.read_posts(folders["cache"], "i:")


def test_without_the_incremental_option_a_complete_collection_stays_as_it_is(folders, years_done):
    api = FakeStackExchange()

    run_later(folders, api, *INCREMENTAL)

    assert api.calls == []


def test_the_incremental_mode_is_off_by_default_and_documented_in_the_help(capsys):
    with pytest.raises(SystemExit):
        collect_cli.main(["--help"])

    out = capsys.readouterr().out
    assert "--incremental" in out and "--stable-days" in out


def test_a_complete_incremental_run_that_has_nothing_to_do_exits_with_code_0(folders, years_done):
    api = FakeStackExchange()

    run_later(folders, api, *INCREMENTAL, "--incremental", now=NOW + timedelta(days=3))

    assert api.calls == []


def test_an_incremental_run_stopped_by_max_requests_exits_with_the_resume_code_and_resumes(
    folders, years_done, capsys
):
    api = FakeStackExchange()

    code = exit_later(folders, api, *INCREMENTAL, "--incremental", "--max-requests", "4")

    assert code == collect_cli.EXIT_RESUME == 3
    assert len(api.calls) == 4 and "4 requêtes" in capsys.readouterr().out
    resumed = FakeStackExchange()
    run_later(folders, resumed, *INCREMENTAL, "--incremental")
    assert len(resumed.calls) == PAGES_FOR_A_DAY - 4  # les 4 pages sauvées ne sont pas refaites


def test_an_incremental_run_stopped_by_the_quota_exits_with_the_resume_code(folders, years_done, capsys):
    code = exit_later(folders, FakeStackExchange(daily_quota=2), *INCREMENTAL, "--incremental")

    assert code == collect_cli.EXIT_RESUME
    captured = capsys.readouterr()
    assert "quota" in captured.err.lower() and "relancez" in captured.err
    resumed = FakeStackExchange()
    run_later(folders, resumed, *INCREMENTAL, "--incremental")
    assert len(resumed.calls) == PAGES_FOR_A_DAY - 2


def test_a_network_failure_or_ctrl_c_during_an_incremental_run_exits_with_the_resume_code(
    folders, years_done, capsys
):
    for failure in ({"fail_on": {3}}, {"interrupt_on": {3}}):
        api = FakeStackExchange(**failure)
        assert exit_later(folders, api, *INCREMENTAL, "--incremental") == collect_cli.EXIT_RESUME
        assert "relancez" in capsys.readouterr().err.lower()
    resumed = FakeStackExchange()
    run_later(folders, resumed, *INCREMENTAL, "--incremental")
    assert len(resumed.calls) == PAGES_FOR_A_DAY - 4  # 2 pages sauvées à chaque panne


def test_a_refusal_of_the_api_during_an_incremental_run_exits_with_the_error_code(folders, years_done):
    api = FakeStackExchange(refuse=(400, 400, "bad_parameter", "key is not valid"))

    code = exit_later(folders, api, *INCREMENTAL, "--incremental")

    assert code == collect_cli.EXIT_ERROR
    assert len(api.calls) == 1


def test_the_key_is_not_printed_nor_written_by_an_incremental_run(folders, years_done, monkeypatch, capsys):
    monkeypatch.setenv("STACKEXCHANGE_KEY", SECRET)
    api = FakeStackExchange()

    run_later(folders, api, *INCREMENTAL, "--incremental")

    assert {call["key"] for call in api.calls} == {SECRET}
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    for path in folders["cache"].iterdir():
        assert SECRET.encode() not in path.read_bytes()


def test_the_incremental_mode_never_asks_a_question(folders, years_done, monkeypatch):
    def refuse_to_ask(*args, **kwargs):
        raise AssertionError("la collecte ne doit rien demander")

    monkeypatch.setattr("builtins.input", refuse_to_ask)
    monkeypatch.setattr("sys.stdin", None)

    run_later(folders, FakeStackExchange(), *INCREMENTAL, "--incremental")


def test_negative_stable_days_are_invalid_arguments(folders, years_done):
    assert exit_later(folders, FakeStackExchange(), "--incremental", "--stable-days", "-1") == 2


def test_the_stable_days_are_an_option(folders, years_done):
    api = FakeStackExchange()

    run_later(folders, api, *INCREMENTAL, "--incremental", "--stable-days", "3", now=NOW + timedelta(days=4))

    assert len(api.calls) == PAGES_FOR_A_DAY  # 4 jours - 3 jours = 1 jour à collecter


def test_collecting_does_not_import_the_models():
    code = (
        "import sys\n"
        "import tag_suggest.cli.collect\n"
        "loaded = [m for m in ('torch', 'sklearn', 'transformers') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
