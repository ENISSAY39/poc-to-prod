"""Historique des métriques : un fichier JSON Lines versionné, complété par ajout, jamais réécrit.

Les octets comptent (le fichier est dans Git) : fin de ligne `\\n` sur toutes les plateformes, et les
lignes passées gardent exactement leurs octets.
"""

from __future__ import annotations

import json

import pytest

from tag_suggest import history


def test_a_missing_file_is_created_with_one_line_per_record(tmp_path):
    path = tmp_path / "docs" / "metrics-history.jsonl"
    records = [{"model": "classic", "decision": "accepted"}, {"model": "bert", "decision": "refused"}]

    history.append_records(path, records)

    lines = path.read_bytes().split(b"\n")
    assert lines[-1] == b""  # le fichier se termine par une fin de ligne
    assert [json.loads(line)["model"] for line in lines[:-1]] == ["classic", "bert"]


def test_new_records_are_appended_without_touching_the_past_bytes(tmp_path):
    path = tmp_path / "metrics-history.jsonl"
    path.write_bytes(b'{"model": "classic", "note": "\xc3\xa9crit \xc3\xa0 la main"}\n{"model":   "bert"}\n')
    before = path.read_bytes()

    history.append_records(path, [{"model": "classic", "n": 2}])

    after = path.read_bytes()
    assert after.startswith(before)  # ni réécriture, ni remise en forme des lignes passées
    assert json.loads(after[len(before) :]) == {"model": "classic", "n": 2}


def test_a_past_file_without_a_final_newline_is_completed_not_rewritten(tmp_path):
    path = tmp_path / "metrics-history.jsonl"
    path.write_bytes(b'{"model": "classic"}')

    history.append_records(path, [{"model": "bert"}])

    assert path.read_bytes() == b'{"model": "classic"}\n{"model": "bert"}\n'


def test_lines_use_unix_line_endings_and_keep_accents_readable(tmp_path):
    path = tmp_path / "metrics-history.jsonl"

    history.append_records(path, [{"reason": "pas de test récent"}])

    content = path.read_bytes()
    assert b"\r" not in content
    assert "pas de test récent".encode() in content  # UTF-8 lisible, pas d'échappement \u00e9


def test_the_records_come_back_in_order(tmp_path):
    path = tmp_path / "metrics-history.jsonl"
    history.append_records(path, [{"n": 1}])
    history.append_records(path, [{"n": 2}, {"n": 3}])

    assert [record["n"] for record in history.read_records(path)] == [1, 2, 3]


def test_a_missing_history_reads_as_empty(tmp_path):
    assert history.read_records(tmp_path / "absent.jsonl") == []


def test_a_corrupted_line_is_an_explicit_error_naming_the_line(tmp_path):
    path = tmp_path / "metrics-history.jsonl"
    path.write_bytes(b'{"n": 1}\npas du json\n')

    with pytest.raises(history.HistoryError, match="ligne 2"):
        history.read_records(path)


def test_nothing_is_written_when_there_is_no_record(tmp_path):
    path = tmp_path / "metrics-history.jsonl"

    history.append_records(path, [])

    assert not path.exists()
