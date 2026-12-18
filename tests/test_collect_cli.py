"""`tag-suggest-collect` : de bout en bout contre une fausse API, dans `tmp_path`, sans réseau ni clé."""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime

import pytest
from fake_stackexchange import FakeStackExchange
from source_files import write_lab1

from tag_suggest import stackexchange
from tag_suggest.cli import collect as collect_cli
from tag_suggest.models.artifact import write_manifest

NOW = datetime(2012, 6, 15, 12, 0, tzinfo=UTC)
SECRET = "S3CR3T-KEY-0123"


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("STACKEXCHANGE_KEY", raising=False)


@pytest.fixture
def folders(tmp_path):
    """Un CSV du lab 1 (vocabulaire recalculé : python, java), un artefact de référence (python, c#)."""
    lab1 = write_lab1(tmp_path / "posts.csv", ["1,python,1,0,One", "2,python,1,0,Two", "3,java,2,0,Three"])
    reference = tmp_path / "reference"
    write_manifest(reference, "classic", ["python", "c#"], [])
    cache, recent = tmp_path / "cache", tmp_path / "recent.jsonl"
    return {"lab1": lab1, "reference": reference, "cache": cache, "recent": recent}


def run(folders, api, *extra, **options):
    collect_cli.main(
        [
            "--lab1-csv", str(folders["lab1"]),
            "--reference", str(folders["reference"]),
            "--cache-dir", str(folders["cache"]),
            "--recent-test", str(folders["recent"]),
            *extra,
        ],
        transport=api.transport,
        now=NOW,
        sleep=lambda seconds: None,
        **options,
    )  # fmt: skip


def test_collects_the_posts_and_freezes_the_recent_test_of_the_reference_vocabulary(folders, capsys):
    api = FakeStackExchange()

    run(folders, api, "--target", "600", "--recent-size", "40")

    assert len(api.calls) == 6 + 1  # 3 années à 2 pages, plus 80 posts récents demandés
    recent = stackexchange.read_recent_test(folders["recent"])
    assert len(recent) == 40
    assert all({"python", "c#"} & set(post["tags"]) for post in recent)  # le vocabulaire du manifeste
    output = capsys.readouterr().out
    assert "Test récent figé : 40 posts" in output
    assert "manifeste" in output


def test_without_manifest_the_vocabulary_is_recomputed_from_the_lab1_csv(folders):
    (folders["reference"] / "manifest.json").unlink()
    api = FakeStackExchange()

    run(folders, api, "--target", "0", "--recent-size", "20")

    recent = stackexchange.read_recent_test(folders["recent"])
    assert recent and all({"python", "java"} & set(post["tags"]) for post in recent)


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


def test_a_used_up_quota_ends_with_a_message_saying_to_run_again_and_a_failure_code(folders, capsys):
    api = FakeStackExchange(daily_quota=2)

    with pytest.raises(SystemExit) as exit_:
        run(folders, api, "--target", "600", "--recent-size", "0")

    assert exit_.value.code not in (0, None)
    message = str(exit_.value.code)
    assert "quota" in message.lower() and "relancez" in message
    assert "2 requêtes" in capsys.readouterr().out  # le bilan est affiché avant
    resumed = FakeStackExchange()
    run(folders, resumed, "--target", "600", "--recent-size", "0")  # le lendemain
    assert len(resumed.calls) == 4  # les 2 premières requêtes ne sont pas refaites


def test_an_unreachable_api_ends_with_a_readable_error(folders):
    api = FakeStackExchange(fail_on={1})

    with pytest.raises(SystemExit, match="injoignable"):
        run(folders, api, "--target", "300", "--recent-size", "0")


def test_a_maximum_number_of_requests_is_an_option(folders, capsys):
    api = FakeStackExchange()

    run(folders, api, "--target", "600", "--recent-size", "0", "--max-requests", "2")

    assert len(api.calls) == 2
    assert "2 requêtes" in capsys.readouterr().out


def test_a_recent_test_already_frozen_is_left_alone_and_the_reference_is_not_needed(folders, capsys):
    run(folders, FakeStackExchange(), "--target", "0", "--recent-size", "20")
    frozen = folders["recent"].read_bytes()
    (folders["reference"] / "manifest.json").unlink()
    folders["lab1"].unlink()  # plus de vocabulaire à lire : le test récent n'est pas retiré de nouveau
    api = FakeStackExchange()

    run(folders, api, "--target", "300", "--recent-size", "20")

    assert folders["recent"].read_bytes() == frozen
    assert len(api.calls) == 3  # seulement les années
    assert "déjà figé" in capsys.readouterr().out


def test_a_pool_too_small_for_the_recent_test_is_reported(folders, capsys):
    api = FakeStackExchange(tags=[["python"], ["rust"], ["rust"], ["rust"]])

    run(folders, api, "--target", "0", "--recent-size", "40")

    assert "25 posts sur 40" in capsys.readouterr().out


def test_collecting_does_not_import_the_models():
    code = (
        "import sys\n"
        "import tag_suggest.cli.collect\n"
        "loaded = [m for m in ('torch', 'sklearn', 'transformers') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
