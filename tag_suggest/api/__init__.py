"""API FastAPI du service de suggestion de tags (ADR-0011).

L'API dépend des modèles (`tag_suggest.models`), jamais l'inverse. Elle n'importe pas torch :
le chargeur d'artefacts n'est importé qu'au démarrage, pour charger les modèles.
"""
