"""Faux suggesteurs et registre de test, partagés par les tests de l'API (aucun poids, aucun torch)."""

from tag_suggest.api.deps import LoadedModel, ModelRegistry


class FakeSuggester:
    """Renvoie toujours les mêmes tags, dans le désordre, pour que l'API doive les trier."""

    def __init__(self, scores: dict[str, float]):
        self.scores = scores
        self.vocabulary = sorted(scores)

    def suggest(self, titles, k=3):
        ranked = sorted(self.scores.items(), key=lambda item: item[1], reverse=True)
        return [ranked[:k] for _ in titles]


class RecordingSuggester(FakeSuggester):
    def __init__(self, scores):
        super().__init__(scores)
        self.titles_seen = []

    def suggest(self, titles, k=3):
        self.titles_seen.extend(titles)
        return super().suggest(titles, k)


CLASSIC_SCORES = {"c#": 0.9, "python": 0.6, ".net": 0.3, "c++": 0.2, "regex": 0.05}
BERT_SCORES = {"python": 0.8, "string": 0.4, "c": 0.1}


def make_registry(classic=None, bert=None):
    models = {}
    if classic is not None:
        models["classic"] = LoadedModel(
            suggester=classic, revision="rev-classic", metrics={"f1_micro": 0.45, "precision@3": 0.34}
        )
    if bert is not None:
        models["bert"] = LoadedModel(suggester=bert, revision="rev-bert", metrics={"f1_micro": 0.44})
    return ModelRegistry(models)
