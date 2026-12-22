"""Pic mémoire d'un modèle dans un processus neuf (ADR-0016, seuil d'acceptation).

Le service gratuit est limité à 512 Mo (ADR-0014) : un nouveau modèle ne doit pas prendre plus que sa
part (`acceptance.MEMORY_LIMITS_MB`). `measure_peak_memory` lance un interpréteur Python tout neuf qui charge
l'artefact avec le chargeur commun et traite des titres, puis lit son propre pic de mémoire résidente.
Un processus neuf, et non le processus de réentraînement : celui-ci a déjà chargé pandas et le
modèle en cours d'entraînement, ce qui fausserait la mesure.

Aucune dépendance en plus : le pic se lit dans `/proc/self/status` (Linux, `VmHWM`), par
`GetProcessMemoryInfo` (Windows, `PeakWorkingSetSize`) ou par `resource` (macOS). Sous Linux, ni
`ru_maxrss` ni un processus fils de `fork` ne conviennent : le pic d'un fils créé par un parent
volumineux inclut celui du parent.

La mémoire projetée, celle des poids ONNX, est comptée : le système pourrait la reprendre, mais il devrait
la relire sur le disque à chaque titre. Mesurez donc sans limite mémoire de conteneur : une limite serrée
fait reprendre ces pages et donne un chiffre trop bas.

    python -m tag_suggest.memory DOSSIER_ARTEFACT < titres.json   # JSON : une liste de titres

Un Mo vaut ici 2**20 octets, comme dans `docker stats`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from tag_suggest.paths import REPO_ROOT

MEGABYTE = 2**20
# Titres passés d'un coup à `suggest()` : la valeur par défaut de l'API. DistilBERT les redécoupe lui-même,
# ici comme en service (`onnx_bert.PREDICT_CHUNK`).
CHUNK_SIZE = 64
K = 3
TIMEOUT_SECONDS = 600


class MemoryMeasureError(Exception):
    """Le pic mémoire n'a pas pu être mesuré ; le message dit pourquoi."""


@dataclass(frozen=True)
class PeakMemory:
    peak_mb: float
    titles: int  # nombre de titres réellement traités par le processus mesuré


def peak_memory_bytes() -> int:
    """Pic de mémoire résidente du processus courant, en octets (rendre de la mémoire ne le baisse pas)."""
    if sys.platform == "win32":
        return _peak_windows()
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="ascii", errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024  # exprimé en ko
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # octets sous macOS, ko ailleurs


def _peak_windows() -> int:
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [  # la structure Win32 PROCESS_MEMORY_COUNTERS
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    process = kernel32.GetCurrentProcess()
    if not kernel32.K32GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo a échoué")
    return counters.PeakWorkingSetSize


def measure_peak_memory(artifact_dir: str | Path, titles: list[str]) -> PeakMemory:
    """Pic mémoire d'un processus neuf qui charge `artifact_dir` et fait suggérer 3 tags à chaque titre."""
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "tag_suggest.memory", str(artifact_dir)],
            input=json.dumps(titles),  # ASCII pur : aucun souci d'encodage sur l'entrée du fils
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            # Le message d'erreur du processus fils (accents) doit se lire quelle que soit la console.
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            cwd=REPO_ROOT,
            timeout=TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MemoryMeasureError(f"le processus de mesure n'a pas pu s'exécuter : {error}") from None
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()
        raise MemoryMeasureError(
            f"le processus de mesure a échoué (code {completed.returncode}) : "
            f"{detail[-1] if detail else 'aucun message'}"
        )
    try:
        report = json.loads(completed.stdout.strip().splitlines()[-1])
        return PeakMemory(peak_mb=report["peak_bytes"] / MEGABYTE, titles=report["titles"])
    except (IndexError, ValueError, KeyError, TypeError) as error:
        raise MemoryMeasureError(f"réponse illisible du processus de mesure : {error!r}") from None


def main(argv: list[str] | None = None) -> None:
    """Le processus mesuré : charge l'artefact, traite les titres lus sur l'entrée standard, dit son pic."""
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        raise SystemExit("usage : python -m tag_suggest.memory DOSSIER_ARTEFACT < titres.json")
    from tag_suggest.models import ArtifactError, load_artifact

    titles = json.loads(sys.stdin.read())
    try:
        suggester = load_artifact(arguments[0])
    except ArtifactError as error:
        raise SystemExit(f"{error}") from None
    for start in range(0, len(titles), CHUNK_SIZE):
        suggester.suggest(titles[start : start + CHUNK_SIZE], K)
    print(json.dumps({"peak_bytes": peak_memory_bytes(), "titles": len(titles)}))


if __name__ == "__main__":
    main()
