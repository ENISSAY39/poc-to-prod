"""Verrou d'inférence du registre, avec de vrais fils : la mémoire du service ne tient qu'une inférence.

Les routes sont synchrones, donc FastAPI les exécute dans un pool de fils.
"""

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fakes import CLASSIC_SCORES, FakeSuggester, make_registry
from tiny_onnx import save_tiny_onnx

from tag_suggest.models.classic import ClassicSuggester

TIMEOUT = 10  # secondes : jamais atteint quand tout va bien


class MeetingSuggester(FakeSuggester):
    """Attend, pendant l'inférence, qu'un autre fil y soit aussi ; note si la rencontre a eu lieu."""

    def __init__(self, scores, barrier):
        super().__init__(scores)
        self.barrier = barrier
        self.met = False

    def suggest(self, titles, k=3):
        try:
            self.barrier.wait(timeout=0.3)
            self.met = True
        except threading.BrokenBarrierError:
            pass
        return super().suggest(titles, k)


@pytest.mark.parametrize("models", [("classic", "classic"), ("classic", "bert")])
def test_two_inferences_never_run_at_the_same_time_even_on_different_models(models):
    barrier = threading.Barrier(2)
    suggesters = {name: MeetingSuggester(CLASSIC_SCORES, barrier) for name in ("classic", "bert")}
    registry = make_registry(**suggesters)

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(registry.suggest, name, ["titre"], 3, 0.0) for name in models]
        answers = [future.result(TIMEOUT) for future in futures]

    assert not any(suggester.met for suggester in suggesters.values())
    assert all(len(answer) == 1 for answer in answers)


def test_a_single_title_passes_between_two_chunks_of_a_batch():
    order = []
    batch_started = threading.Event()

    class Suggester(FakeSuggester):
        def suggest(self, titles, k=3):
            order.extend(titles)
            if titles[0] == "batch 0":
                batch_started.set()
                # Le premier chunk garde le verrou jusqu'à ce que le titre seul soit dans la file.
                deadline = time.monotonic() + TIMEOUT
                while registry.inference_lock.waiting == 0 and time.monotonic() < deadline:
                    time.sleep(0.001)
            return super().suggest(titles, k)

    registry = make_registry(classic=Suggester(CLASSIC_SCORES))

    with ThreadPoolExecutor(2) as pool:
        titles = [f"batch {i}" for i in range(5)]
        batch = pool.submit(registry.suggest, "classic", titles, 3, 0.0, 1)
        assert batch_started.wait(TIMEOUT)
        single = pool.submit(registry.suggest, "classic", ["seul"], 3, 0.0)
        single.result(TIMEOUT)
        batch.result(TIMEOUT)

    assert order == ["batch 0", "seul", "batch 1", "batch 2", "batch 3", "batch 4"]


def test_an_inference_that_fails_does_not_block_the_next_one():
    class Suggester(FakeSuggester):
        def suggest(self, titles, k=3):
            if titles == ["panne"]:
                raise RuntimeError("panne")
            return super().suggest(titles, k)

    registry = make_registry(classic=Suggester(CLASSIC_SCORES))
    with pytest.raises(RuntimeError, match="panne"):
        registry.suggest("classic", ["panne"], 3, 0.0)

    with ThreadPoolExecutor(1) as pool:
        assert len(pool.submit(registry.suggest, "classic", ["titre"], 3, 0.0).result(TIMEOUT)) == 1


def test_the_api_serves_classic_and_onnx_bert_without_torch(tmp_path):
    titles, tags = ["snake list", "bean stream", "snake dict", "bean class"], [["python"], ["java"]] * 2
    classic = ClassicSuggester(["python", "java"], C_grid=(1,)).fit(titles, tags, titles, tags)
    classic.save(tmp_path / "classic")
    save_tiny_onnx(tmp_path / "bert")
    code = (
        "import sys\n"
        "from fastapi.testclient import TestClient\n"
        "from tag_suggest.api.app import app\n"
        "with TestClient(app) as client:\n"
        "    assert client.get('/api/health').status_code == 200\n"
        "    for model in ('classic', 'bert'):\n"
        "        answer = client.post('/api/suggestions', json={'title': 'snake', 'model': model})\n"
        "        assert answer.json()['tags'][0]['tag'] == 'python', answer.text\n"
        "loaded = {'torch', 'transformers', 'onnx'} & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "TAG_SUGGEST_MODELS"}
    env["TAG_SUGGEST_ARTIFACTS_DIR"] = str(tmp_path)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
