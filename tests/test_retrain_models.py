"""`retrain.retrain_models` : les deux modèles d'une exécution, chacun face à son prédécesseur.

Le seam est le module `retrain` (fonctions publiques), sans la ligne de commande, ni Hub, ni Git. Une
exécution complète, avec de vrais entraînements minuscules (`first_run`), sert à tout le fichier. Les
autres tests reprennent ses artefacts et choisissent les scores du nouveau modèle (`bench`) : ils ne
vérifient que ce qui est comparé et décidé. Les prédécesseurs, eux, sont toujours de vrais artefacts.
"""

from __future__ import annotations

import json
import shutil
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from tiny_bert import save_tiny_distilbert
from tiny_onnx import save_tiny_onnx

from tag_suggest import acceptance, memory, model_card, prepare, retrain, training
from tag_suggest.models import bert as bert_module
from tag_suggest.models import load_artifact
from tag_suggest.models.artifact import read_manifest, write_manifest
from tag_suggest.models.classic import ClassicSuggester
from tag_suggest.models.onnx_bert import OnnxBertSuggester

# Les mots snake, bean et sharp sont ceux du BERT publié de tests/tiny_onnx.py, qui ne connaît pas `go`.
TITLES = {
    "python": "snake python list {i}",
    "java": "bean java stream {i}",
    "c#": "sharp c sort {i}",
    "go": "go async file {i}",
}
POSTS_PER_TAG, HISTORICAL_PER_TAG, RECENT_PER_TAG = 20, 3, 2
PEAKS = {"classic": 250.0, "bert": 150.0}


def make_dataset(with_recent: bool = True) -> prepare.PreparedDataset:
    rows, historical, recent = [], [], []
    for t, (tag, title) in enumerate(TITLES.items()):
        for i in range(POSTS_PER_TAG):
            post_id = 100 * (t + 1) + i
            rows.append((post_id, None, title.format(i=i), [tag], "lab1"))
            if i < HISTORICAL_PER_TAG:
                historical.append(post_id)
            elif with_recent and i < HISTORICAL_PER_TAG + RECENT_PER_TAG:
                rows[-1] = (post_id, "2026-03-01T00:00:00+00:00", title.format(i=i), [tag], "api")
                recent.append(post_id)
    posts = pd.DataFrame(rows, columns=prepare.COLUMNS)
    return prepare.prepare_dataset(posts, historical, seed=5, recent_test_ids=recent, min_tag_examples=5)


@pytest.fixture(scope="module")
def posts():
    return make_dataset()


def publish_weak_classic(directory: Path) -> None:
    """Un modèle classique qui ne connaît qu'un tag du dataset, et trois qui n'y sont pas."""
    tags = ["python", "perl", "lua", "scala"]
    titles, labels = (
        [f"{tag} question {i}" for tag in tags for i in range(3)],
        [[t] for t in tags for _ in "abc"],
    )
    ClassicSuggester(tags, C_grid=(1,)).fit(titles, labels, titles, labels).save(directory)


def publish_torch_bert(directory: Path) -> None:
    """L'ancien BERT, vu d'ici : son type suffit, ses poids ne doivent pas être lus."""
    write_manifest(directory, "bert", ["python", "java"], [])


def record_suggestions(patch: pytest.MonkeyPatch) -> list[tuple[list[str], int]]:
    """Note les titres et le `k` de chaque appel au BERT ONNX, qui les découpe toujours de la même façon."""
    calls, suggest = [], OnnxBertSuggester.suggest

    def recording(self, titles, k=3):
        calls.append((list(titles), k))
        return suggest(self, titles, k)

    patch.setattr(OnnxBertSuggester, "suggest", recording)
    return calls


def fake_measure(peaks, calls):
    def measure(artifact_dir, titles):
        calls.append((Path(artifact_dir), len(titles)))
        peak = peaks[Path(artifact_dir).name]
        if isinstance(peak, str):  # la raison d'un échec
            raise memory.MemoryMeasureError(peak)
        return memory.PeakMemory(peak_mb=peak, titles=len(titles))

    return measure


@pytest.fixture(scope="module")
def first_run(tmp_path_factory, posts):
    """La première exécution avec DistilBERT, pour de vrai : l'ancien BERT publié n'est pas comparable."""
    root = tmp_path_factory.mktemp("first-run")
    publish_weak_classic(root / "published" / "classic")
    publish_torch_bert(root / "published" / "bert")
    save_tiny_distilbert(root / "distilbert")
    tiny = replace(
        bert_module.RETRAINING_HYPERPARAMETERS,
        pretrained=str(root / "distilbert"),
        max_epochs=2,
        batch_size=8,
    )
    measured = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bert_module, "RETRAINING_HYPERPARAMETERS", tiny)
        patch.setattr(memory, "measure_peak_memory", fake_measure(PEAKS, measured))
        suggestions = record_suggestions(patch)
        classic, bert = retrain.retrain_models(
            posts,
            published_dir=root / "published",
            candidates_dir=root / "candidates",
            checkpoints_dir=root / "checkpoints",
        )
    return SimpleNamespace(root=root, classic=classic, bert=bert, measured=measured, suggestions=suggestions)


# --- une exécution complète ---


def test_a_run_trains_both_models_on_the_same_data(first_run, posts):
    assert (first_run.classic.model, first_run.bert.model) == retrain.MODELS
    for outcome, artifact_type in ((first_run.classic, "classic"), (first_run.bert, "bert-onnx")):
        manifest = read_manifest(outcome.candidate_dir)
        assert outcome.candidate_dir == first_run.root / "candidates" / outcome.model
        assert (manifest.type, manifest.data_revision) == (artifact_type, posts.revision)
        assert outcome.new_vocabulary_size == len(manifest.vocabulary) == 4


def test_a_new_model_is_evaluated_exactly_like_a_published_one(first_run, posts, monkeypatch):
    # Le score d'un titre dépend un peu de ceux traités avec lui (int8) : l'ancien et le nouveau modèle ne
    # se comparent que s'ils reçoivent les mêmes titres, dans le même ordre et d'un seul coup.
    suggestions = record_suggestions(monkeypatch)

    for outcome in (first_run.classic, first_run.bert):
        assert outcome.new == retrain.score(load_artifact(outcome.candidate_dir), posts)
    assert suggestions == first_run.suggestions
    assert [len(titles) for titles, _ in suggestions] == [12, 8]


def test_the_memory_of_each_model_is_measured_on_its_own_artifact(first_run):
    assert first_run.measured == [(first_run.root / "candidates" / m, 1000) for m in retrain.MODELS]
    assert {o.model: o.memory_mb for o in (first_run.classic, first_run.bert)} == PEAKS


def test_the_checkpoints_of_bert_stay_in_the_given_folder(first_run):
    checkpoints = first_run.root / "checkpoints"

    assert {path.relative_to(checkpoints).as_posix() for path in checkpoints.rglob("*.*")} == {
        "bert/best.pt",
        "bert/last.pt",
    }


def test_the_classic_model_is_judged_against_its_predecessor(first_run):
    outcome = first_run.classic

    assert not outcome.is_first
    assert outcome.decision.accepted
    assert outcome.new.recent["f1_micro"] == pytest.approx(0.5)  # le bon tag et deux autres, à chaque fois
    assert outcome.old.recent["f1_micro"] < 0.5
    assert (outcome.old_vocabulary_size, outcome.lost_tags) == (4, ("lua", "perl", "scala"))
    assert outcome.restricted.tags == 1
    assert outcome.reference is None


def test_the_first_bert_is_only_shown_next_to_the_classic_model_of_the_same_run(first_run):
    outcome = first_run.bert

    assert outcome.is_first
    assert outcome.decision.accepted
    assert outcome.to_publish
    assert outcome.reference == retrain.Reference("classic", candidate=True, scores=first_run.classic.new)
    assert (outcome.old_vocabulary_size, outcome.lost_tags, outcome.restricted) == (None, (), None)


# --- ce qui est comparé et décidé ---


def scores(f1: float) -> dict[str, float]:
    return dict.fromkeys(retrain.METRIC_NAMES, f1)


class RetrainBench:
    """Une exécution dont on choisit les prédécesseurs, les pics mémoire et les F1 des nouveaux modèles."""

    def __init__(self, tmp_path, artifacts: Path, monkeypatch, posts):
        self.published, self.candidates = tmp_path / "published", tmp_path / "candidates"
        self.checkpoints = tmp_path / "checkpoints"
        self.artifacts, self.posts = artifacts, posts
        self.f1 = {"classic": 0.9, "bert": 0.9}  # mieux que les prédécesseurs de ce fichier
        self.peaks = dict(PEAKS)
        self.trained: list[str] = []
        self.before_training = lambda: None
        monkeypatch.setattr(training, "train_and_save", self._train)
        monkeypatch.setattr(memory, "measure_peak_memory", fake_measure(self.peaks, []))
        shutil.copytree(artifacts.parent / "published", self.published)

    def _train(self, model, dataset, output, **options):
        self.before_training()
        self.trained.append(model)
        shutil.copytree(self.artifacts / model, output, dirs_exist_ok=True)
        new = scores(self.f1[model])
        return training.TrainedModel(results={}, historical=new, recent=new if len(dataset.recent) else None)

    def publish_onnx_bert(self) -> Path:
        shutil.rmtree(self.published / "bert")
        return save_tiny_onnx(self.published / "bert")

    def run(self, **options) -> dict[str, retrain.ModelOutcome]:
        outcomes = retrain.retrain_models(
            self.posts,
            published_dir=self.published,
            candidates_dir=self.candidates,
            checkpoints_dir=self.checkpoints,
            **options,
        )
        assert [outcome.model for outcome in outcomes] == self.trained
        return {outcome.model: outcome for outcome in outcomes}


@pytest.fixture
def bench(tmp_path, first_run, monkeypatch, posts):
    return RetrainBench(tmp_path, first_run.root / "candidates", monkeypatch, posts)


def test_the_models_are_trained_in_the_same_order_whatever_the_request(bench):
    bench.run(models=("bert", "classic"))

    assert bench.trained == ["classic", "bert"]


def test_an_unknown_model_is_refused_before_any_training(bench):
    with pytest.raises(ValueError, match="gpt"):
        bench.run(models=("classic", "gpt"))
    assert bench.trained == []


def test_the_classic_model_can_be_retrained_alone(bench):
    shutil.rmtree(bench.published / "bert")  # pas téléchargé quand on ne le demande pas

    assert list(bench.run(models=("classic",))) == ["classic"]


def test_bert_can_be_retrained_alone_next_to_the_published_classic_model(bench, first_run):
    outcomes = bench.run(models=("bert",))

    assert list(outcomes) == ["bert"]
    assert outcomes["bert"].reference == retrain.Reference(
        "classic", candidate=False, scores=first_run.classic.old
    )


@pytest.mark.parametrize(
    ("f1", "accepted"),
    [
        ({"classic": 0.9, "bert": 0.2}, {"classic": True, "bert": False}),
        ({"classic": 0.0, "bert": 0.9}, {"classic": False, "bert": True}),
    ],
)
def test_each_model_is_judged_alone(bench, f1, accepted):
    bench.publish_onnx_bert()
    bench.f1 = f1

    outcomes = bench.run()

    assert {model: outcome.to_publish for model, outcome in outcomes.items()} == accepted


def test_a_published_onnx_bert_is_a_predecessor_like_any_other(bench):
    bench.publish_onnx_bert()

    outcome = bench.run()["bert"]

    assert not outcome.is_first
    assert outcome.reference is None
    # Il ne connaît que 3 tags, donc les suggère toujours tous : juste pour trois posts sur quatre.
    assert outcome.old.recent["f1_micro"] == pytest.approx(2 * 3 / (3 * 4 + 4))
    assert (outcome.old_vocabulary_size, outcome.new_vocabulary_size, outcome.lost_tags) == (3, 4, ())
    # Sur ses seuls tags, il est toujours juste, et le nouveau modèle ne peut suggérer que les mêmes.
    restricted = outcome.restricted
    assert (restricted.tags, restricted.n_historical, restricted.n_recent) == (3, 9, 6)
    assert restricted.old.recent["f1_micro"] == restricted.new.recent["f1_micro"] == pytest.approx(0.5)


def test_no_onnx_model_stays_loaded_during_the_training_nor_after_the_run(bench, monkeypatch):
    # Pour la mémoire, et parce que Windows ne remplace pas un fichier de poids encore projeté en mémoire.
    loaded, during_training = [], []
    load = OnnxBertSuggester.load.__func__

    def recording_load(cls, directory, vocabulary):
        suggester = load(cls, directory, vocabulary)
        loaded.append(weakref.ref(suggester))
        return suggester

    monkeypatch.setattr(OnnxBertSuggester, "load", classmethod(recording_load))
    bench.publish_onnx_bert()
    bench.before_training = lambda: during_training.extend(ref() for ref in loaded)
    bench.run(models=("bert",))

    assert during_training == [None]  # le modèle publié, déjà évalué
    assert [ref() for ref in loaded] == [None, None]  # puis le nouveau, relu pour les tags du publié


def test_scores_among_all_the_tags_are_the_usual_scores(bench):
    # Les scores restreints passent par le classement complet des tags, pas les autres.
    suggester = load_artifact(bench.artifacts / "bert")

    assert retrain.score_among(suggester, bench.posts, bench.posts.vocabulary) == retrain.score(
        suggester, bench.posts
    )


@pytest.mark.parametrize("published", ["the old torch model", "nothing"])
def test_without_a_comparable_predecessor_bert_has_no_score_to_beat(bench, published):
    if published == "nothing":
        shutil.rmtree(bench.published / "bert")
    bench.f1["bert"] = 0.01

    outcome = bench.run()["bert"]

    assert outcome.is_first
    assert outcome.to_publish


@pytest.mark.parametrize("force", [False, True])
def test_the_first_bert_is_shown_next_to_the_classic_model_served_with_it(bench, force):
    bench.f1["classic"] = 0.0  # refusé : c'est l'ancien qui reste en service, sauf avec `force`

    outcomes = bench.run(force=force)

    classic, reference = outcomes["classic"], outcomes["bert"].reference
    assert reference == retrain.Reference("classic", force, classic.new if force else classic.old)


@pytest.mark.parametrize(
    ("peak", "reason"), [(181.0, "limite de 180 Mo"), ("processus tué", "non mesurée : processus tué")]
)
def test_the_first_bert_must_still_fit_in_memory(bench, peak, reason):
    bench.peaks["bert"] = peak

    outcome = bench.run()["bert"]

    assert not outcome.to_publish
    assert reason in outcome.decision.reason


def test_the_first_bert_is_refused_without_a_recent_test(bench):
    bench.posts = make_dataset(with_recent=False)

    outcome = bench.run()["bert"]

    assert not outcome.to_publish
    assert "pas de test récent" in outcome.decision.reason
    assert "pas de test récent" in retrain.comparison_table(outcome)


def test_the_same_peak_is_fine_for_the_classic_model_and_too_much_for_bert(bench):
    bench.peaks |= {"classic": 200.0, "bert": 200.0}

    outcomes = bench.run()

    assert outcomes["classic"].to_publish
    assert "limite 300 Mo" in outcomes["classic"].decision.reason
    assert not outcomes["bert"].to_publish
    assert "limite de 180 Mo" in outcomes["bert"].decision.reason


def test_the_memory_limit_of_each_model_can_be_changed(bench):
    bench.peaks |= {"classic": 150.0, "bert": 350.0}

    outcomes = bench.run(memory_limits_mb={"classic": 100, "bert": 400})

    assert {model: outcome.to_publish for model, outcome in outcomes.items()} == {
        "classic": False,
        "bert": True,
    }


def test_a_model_without_a_given_limit_keeps_its_default_one(bench):
    bench.peaks["classic"] = 301.0

    outcomes = bench.run(memory_limits_mb={"bert": 1000})

    assert "limite de 300 Mo" in outcomes["classic"].decision.reason


def test_force_marks_only_the_refused_models(bench):
    bench.publish_onnx_bert()
    bench.f1["bert"] = 0.1

    outcomes = bench.run(force=True)

    assert {model: outcome.forced for model, outcome in outcomes.items()} == {"classic": False, "bert": True}
    assert all(outcome.to_publish for outcome in outcomes.values())
    assert not outcomes["bert"].decision.accepted


@pytest.mark.parametrize(
    ("models", "broken"),
    [
        (("classic", "bert"), "bert/model.onnx"),
        (("classic", "bert"), "bert/manifest.json"),
        (("classic", "bert"), "classic/manifest.json"),
        (("bert",), "classic/manifest.json"),  # la référence du premier BERT
    ],
)
def test_an_unreadable_published_model_stops_the_run_before_any_training(bench, models, broken):
    if broken.startswith("bert"):
        bench.publish_onnx_bert()
    (bench.published / broken).write_text("version https://git-lfs.github.com/spec/v1", encoding="utf-8")

    with pytest.raises(retrain.RetrainError, match="inutilisable"):
        bench.run(models=models)
    assert bench.trained == []


def test_a_missing_published_classic_model_stops_the_run_before_any_training(bench):
    shutil.rmtree(bench.published / "classic")

    with pytest.raises(retrain.RetrainError, match="classic"):
        bench.run()
    assert bench.trained == []


# --- la ligne de l'historique ---


def record_of(outcome, posts) -> dict:
    record = retrain.history_record(
        outcome, posts, date="2026-12-21T10:00:00+01:00", dataset_hub_revision="d1", baseline_revision="w1"
    )
    return json.loads(json.dumps(record))  # une ligne JSON


def test_the_history_line_of_a_first_model_has_a_reference_and_no_old_model(first_run, posts):
    record = record_of(replace(first_run.bert, published_revision="w2"), posts)

    assert record["model"] == "bert"
    assert record["old"] is None
    assert record["reference"] == {
        "model": "classic",
        "candidate": True,
        "historical_test": first_run.classic.new.historical,
        "recent_test": first_run.classic.new.recent,
    }
    assert record["new"] == {
        "historical_test": first_run.bert.new.historical,
        "recent_test": first_run.bert.new.recent,
    }
    assert record["vocabulary"] == {"old": None, "new": 4, "min_tag_examples": 5, "lost": []}
    assert record["restricted_to_published_tags"] is None
    assert (record["decision"], record["forced"], record["published_revision"]) == ("accepted", False, "w2")
    assert (record["memory_peak_mb"], record["baseline_revision"]) == (150.0, "w1")


def test_the_history_line_of_a_model_with_a_predecessor_has_no_reference(first_run, posts):
    record = record_of(first_run.classic, posts)

    assert record["reference"] is None
    assert record["old"]["recent_test"] == first_run.classic.old.recent
    assert record["vocabulary"]["old"] == 4
    assert record["restricted_to_published_tags"]["tags"] == 1
    assert record["published_revision"] is None
    assert record.keys() == record_of(first_run.bert, posts).keys()


# --- les tableaux ---


def test_the_table_of_a_model_with_a_predecessor_compares_old_and_new(first_run):
    text = retrain.comparison_table(first_run.classic)

    assert "ancien" in text
    assert "nouveau" in text
    assert "3 tag(s) publié(s) absent(s) du nouveau : lua, perl, scala" in text
    assert "sur les seuls 1 tags du modèle publié" in text
    assert "décision : accepté (" in text


def test_the_table_of_a_first_model_names_the_model_it_is_shown_next_to(first_run):
    text = retrain.comparison_table(first_run.bert)

    header = next(line for line in text.splitlines() if "métrique" in line)
    assert "modèle classique" in header
    assert "DistilBERT" in header
    assert "ancien" not in text
    assert "à titre informatif" in text
    assert "décision : premier modèle, sans prédécesseur (" in text


@pytest.mark.parametrize(
    ("force", "candidate_text"), [(True, "réentraîné dans la même exécution"), (False, "déjà publié")]
)
def test_the_table_says_which_classic_model_is_the_reference(bench, force, candidate_text):
    bench.f1["classic"] = 0.0

    assert candidate_text in retrain.comparison_markdown(bench.run(force=force)["bert"])


def test_the_verdict_is_the_same_in_the_tables_and_in_the_model_card(first_run, posts):
    refused = replace(first_run.bert, decision=acceptance.Decision(False, "trop gros"))

    for outcome, verdict in (
        (first_run.classic, "accepté"),
        (first_run.bert, "premier modèle, sans prédécesseur"),
        (refused, "refusé"),
        (replace(refused, forced=True), "refusé, publié avec --force"),
    ):
        assert retrain.verdict_text(outcome) == verdict
        assert model_card.verdict(record_of(outcome, posts)) == verdict


def test_the_summary_has_one_section_per_model(first_run):
    refused = replace(first_run.classic, decision=acceptance.Decision(False, "F1 en baisse"))

    summary = retrain.summary_markdown([refused, first_run.bert])

    classic, bert = summary.split("### DistilBERT")
    assert classic.startswith("### Modèle classique\n")
    assert "**Décision : refusé.** F1 en baisse" in classic
    assert "| test | métrique | ancien | nouveau | écart |" in classic
    assert ": 250 Mo." in classic
    assert "**Décision : premier modèle, sans prédécesseur.** pas de prédécesseur" in bert
    assert "| test | métrique | modèle classique | DistilBERT | écart |" in bert
    assert f"| récent | f1_micro | {first_run.classic.new.recent['f1_micro']:.4f} |" in bert
    assert ": 150 Mo." in bert
