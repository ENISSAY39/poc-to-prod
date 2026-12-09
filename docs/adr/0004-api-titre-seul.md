# API : le titre seul en entrée, sans corps de question

Le plan du cours prévoit une API qui reçoit le titre et le corps d'une question. Les données du lab n'ont pas de corps de question : elles ne contiennent que le titre et les tags de chaque post. Les deux modèles n'ont donc vu que des titres à l'entraînement. L'API ne prend que le titre, ce qui est un écart assumé avec le plan du cours.

## Considered Options

- **Titre et corps de question** (ce que demande le plan) : un corps donnerait plus de signal, mais aucun modèle n'a été entraîné ni évalué avec. Il faudrait collecter d'autres données et réentraîner, ce qui sort du périmètre du service.
- **Corps de question accepté mais ignoré** : l'API suivrait la lettre du plan, mais un champ sans effet laisserait croire que le corps compte dans la suggestion.

## Consequences

Le contrat de l'API (ADR-0011) n'a aucun champ pour le corps. L'ajouter plus tard demanderait de nouvelles données, un réentraînement et de nouveaux artefacts, pas seulement un changement de route.
