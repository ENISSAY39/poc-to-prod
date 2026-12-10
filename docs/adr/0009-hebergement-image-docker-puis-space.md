---
status: superseded by ADR-0014
---

# Hébergement : une image Docker d'abord, l'hébergeur final tranché selon la réponse de l'enseignant

Le plan du cours demande un déploiement sur Hugging Face Spaces. Depuis juillet 2026, créer un Space Docker demande un compte PRO (9 $/mois), et le compte Hugging Face de l'étudiant n'est pas PRO et n'appartient à aucune organisation (constat de décembre 2026). On construit donc d'abord une image Docker unique (ADR-0010), testée en CI et lancée en local avec une seule commande, quel que soit l'hébergeur. Le choix final se fait en dernier, selon la réponse de l'enseignant : un Space Docker avec PRO ou une organisation de l'école, sinon un Space Gradio gratuit sur ZeroGPU. Seul le job de déploiement dépend de ce choix, et les chemins publics de l'API (`/api`) sont les mêmes dans les deux cas (ADR-0011).

## Considered Options

- **Space Docker** : l'image et le Nginx du conteneur sont utilisés tels quels (le Dockerfile est envoyé, HF construit l'image). Il faut un compte PRO ou une organisation de l'école, ce qui est hors de portée du compte actuel.
- **Space Gradio gratuit sur ZeroGPU** : un compte gratuit peut en créer jusqu'à 2. Les dépendances sont exportées depuis le lockfile (ADR-0012) et l'application Gradio expose les mêmes routes `/api` avec une petite interface Gradio. Ce repli doit être vérifié par un essai : les routes FastAPI sur ZeroGPU, la présence probablement obligatoire d'une fonction `@spaces.GPU` et la RAM disponible (non documentée) sont des inconnues.
- **Azure** : le push de l'image vers un registre et le déploiement sur Azure sont hors périmètre tant que cet hébergement n'est pas retenu.

## Consequences

Tant que la réponse de l'enseignant manque, cette ADR reste `proposed` : elle passera à `accepted` avec le choix final, ou sera remplacée si l'hébergement change. Avec un Space Gradio, l'interface Streamlit et Nginx ne sont pas exposés publiquement. L'image Docker permet quand même à l'enseignant de vérifier les points 3 et 4 du plan (FastAPI + Streamlit). Les poids restent téléchargés à une révision épinglée : pendant le build de l'image (ADR-0003), ou avec `preload_from_hub` pour un Space Gradio. Le token Hugging Face du déploiement est limité en écriture au seul Space.
