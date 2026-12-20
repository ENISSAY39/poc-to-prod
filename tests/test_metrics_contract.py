"""Le test récent dans `metrics.json` ne change ni `GET /api/models` ni le tableau de l'interface (ADR-0016).

Un vrai artefact classique, entraîné sur de petites données avec un test récent, est chargé par
l'API comme en production : les clés actuelles de `metrics.json` (test historique) sont servies
telles quelles, et l'objet `recent_test` ajouté à part n'ajoute rien au tableau des métriques.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tag_suggest import prepare, training
from tag_suggest.api.app import create_app
from tag_suggest.api.deps import get_registry, load_registry
from tag_suggest.ui.results import metrics_table

VOCABULARY = ["python", "java"]


def posts(n: int, first_id: int, source: str, date: str | None) -> list[tuple]:
    return [
        (first_id + i, date, f"{tag} question number {first_id + i}", [tag], source)
        for i in range(n)
        for tag in [VOCABULARY[i % 2]]
    ]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Un artefact entraîné sur un dataset avec test récent, et un autre sur un dataset sans."""
    root = tmp_path_factory.mktemp("contract")
    historical = posts(8, 1, "lab1", None)
    recent = posts(6, 1001, "api", "2026-03-01T00:00:00+00:00")
    rest = posts(30, 101, "lab1", None)
    for name, rows in (("with-recent", historical + recent + rest), ("without-recent", historical + rest)):
        frame = pd.DataFrame(rows, columns=prepare.COLUMNS)
        dataset = prepare.prepare_dataset(
            frame,
            [row[0] for row in historical],
            recent_test_ids=[row[0] for row in recent] if name == "with-recent" else [],
            min_tag_examples=1,
        )
        training.train_and_save("classic", dataset, root / name / "classic", seed=dataset.seed)
    return root


def served_models(artifacts: Path) -> dict:
    app = create_app(load_models=False)
    registry = load_registry(artifacts, "test-revision", ["classic"])
    app.dependency_overrides[get_registry] = lambda: registry
    return TestClient(app).get("/api/models").json()


def test_the_api_serves_metrics_json_as_it_is_with_the_recent_test_in_its_own_object(trained):
    saved = json.loads((trained / "with-recent" / "classic" / "metrics.json").read_text(encoding="utf-8"))

    served = served_models(trained / "with-recent")

    assert served["classic"]["metrics"] == saved
    assert set(saved["recent_test"]) == {"precision@3", "recall@3", "f1_micro", "f1_macro", "n_test"}
    assert saved["recent_test"]["n_test"] == 6
    assert saved["n_test"] == 8  # les clés actuelles restent celles du test historique


def test_the_historical_keys_are_the_same_with_or_without_a_recent_test(trained):
    with_recent = served_models(trained / "with-recent")["classic"]["metrics"]
    without_recent = served_models(trained / "without-recent")["classic"]["metrics"]

    assert "recent_test" not in without_recent
    assert set(with_recent) - {"recent_test"} == set(without_recent)


def test_the_interface_table_does_not_show_the_recent_test(trained):
    table = metrics_table(served_models(trained / "with-recent"))

    assert list(table.columns) == ["precision@3", "recall@3", "f1_micro", "f1_macro"]
    assert table.loc["classic", "f1_micro"] == pytest.approx(
        json.loads((trained / "with-recent" / "classic" / "metrics.json").read_text("utf-8"))["f1_micro"]
    )
