"""Mesure du pic mémoire d'un modèle, dans un processus neuf (ADR-0016).

Vrais sous-processus Python, vrai modèle classique entraîné sur trois titres et BERT ONNX minuscule : la
mesure doit marcher à l'identique sous Linux (`/proc`) et sous Windows (`GetProcessMemoryInfo`), sans
dépendance en plus. Aucun réseau.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from tiny_onnx import save_tiny_onnx

from tag_suggest import memory
from tag_suggest.models.classic import ClassicSuggester
from tag_suggest.paths import REPO_ROOT

VOCABULARY = ["python", "java"]
MEGABYTE = 2**20


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    directory = tmp_path_factory.mktemp("classic")
    titles = ["python list sort", "python dict", "java stream", "java class"] * 3
    tags = [["python"], ["python"], ["java"], ["java"]] * 3
    ClassicSuggester(VOCABULARY, C_grid=(1,)).fit(titles, tags, titles, tags).save(directory)
    return directory


def test_the_peak_of_a_process_is_reported_in_bytes_and_never_goes_down():
    # Dans un processus neuf : le pic de celui de pytest dépend de tout ce que les autres tests ont chargé.
    script = (
        "import json, numpy as np\n"
        "from tag_suggest import memory\n"
        "before = memory.peak_memory_bytes()\n"
        "block = np.ones(100 * 2**20 // 8)\n"  # 100 Mo réellement touchés
        "during = memory.peak_memory_bytes()\n"
        "del block\n"
        "after = memory.peak_memory_bytes()\n"
        "print(json.dumps([before, during, after]))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, cwd=REPO_ROOT
    )
    before, during, after = json.loads(completed.stdout.strip().splitlines()[-1])

    assert before > 10 * MEGABYTE  # un interpréteur Python avec numpy pèse bien plus que 10 Mo
    assert during >= before + 90 * MEGABYTE
    # Un pic ne redescend pas quand la mémoire est rendue. Marge d'un Mo : sous Linux, `VmHWM` ne retient le
    # sommet qu'au moment où des pages sont rendues, et peut se retrouver quelques centaines de ko plus bas
    # que la lecture précédente (qui comptait la mémoire de cette lecture même).
    assert after >= during - MEGABYTE
    assert after >= before + 90 * MEGABYTE  # surtout : les 100 Mo rendus sont toujours comptés


def test_a_fresh_process_loads_the_artifact_and_processes_all_the_titles(artifact):
    titles = [f"python list number {i}" for i in range(250)]

    measure = memory.measure_peak_memory(artifact, titles)

    assert measure.titles == 250
    assert 20 < measure.peak_mb < 1000  # sklearn et numpy chargés : bien au-delà d'un interpréteur vide


def test_the_onnx_bert_is_measured_like_in_the_service_without_torch(tmp_path):
    titles = [f"snake bean number {i}" for i in range(130)]

    measure = memory.measure_peak_memory(save_tiny_onnx(tmp_path / "bert"), titles)

    assert measure.titles == 130
    assert 20 < measure.peak_mb < 150  # onnxruntime et numpy ; torch seul pèse bien plus


def test_the_peak_belongs_to_the_fresh_process_not_to_the_one_that_asks(artifact):
    hungry = np.ones(600 * MEGABYTE // 8)  # le processus de test pèse maintenant plus de 600 Mo
    try:
        measure = memory.measure_peak_memory(artifact, ["python list"])
    finally:
        del hungry

    assert measure.peak_mb < 600


def test_a_folder_that_is_not_an_artifact_is_an_explicit_error(tmp_path):
    with pytest.raises(memory.MemoryMeasureError, match="manifest"):
        memory.measure_peak_memory(tmp_path, ["python list"])


def test_an_error_message_with_accents_comes_back_readable_on_any_console(tmp_path):
    manifest = {
        "format_version": 1,
        "type": "x",
        "vocabulary": [],
        "libraries": {},
        "trained_at": "",
        "git_commit": None,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(memory.MemoryMeasureError, match="type de modèle 'x' inconnu"):
        memory.measure_peak_memory(tmp_path, ["python list"])
