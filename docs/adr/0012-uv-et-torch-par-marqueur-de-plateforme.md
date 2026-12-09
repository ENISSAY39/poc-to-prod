# Dépendances : `pyproject.toml` et lockfile uv, torch choisi par marqueur de plateforme

Les dépendances du lab 1 tiennent dans un `requirements.txt` sans lockfile, figé sur torch CUDA. Il ne convient donc ni à l'image Docker, qui tourne sur CPU, ni à des installations reproductibles. Un `pyproject.toml` et un lockfile uv le remplacent, sur Python 3.12. torch vient de l'index CUDA 13.2 sous Windows (la machine de développement, ADR-0002) et de l'index CPU sous Linux (l'image et la CI), choisi par un marqueur de plateforme : aucun flag à retenir. Les dépendances de développement (tests, lint) et celles des notebooks sont dans des groupes séparés, et l'image les installe sans eux.

## Considered Options

- **Garder `requirements.txt`** : rien à migrer, mais pas de lockfile, et torch reste figé sur CUDA, ce qui alourdit l'image.
- **Choisir l'index de torch par un flag à l'installation** : le marqueur de plateforme évite de devoir retenir le bon flag selon la machine.

## Consequences

Le lockfile couvre les deux plateformes. Le Space Gradio, s'il est retenu, reçoit ses dépendances exportées depuis ce lockfile (ADR-0009). Le CLAUDE.md et le README remplacent `requirements.txt` par les commandes uv.
