# Conteneur : une seule image avec Nginx devant FastAPI et Streamlit, supervisée par supervisord

Le service est composé d'une API FastAPI et d'une interface Streamlit, qui doivent répondre sur une seule adresse publique. L'image est compatible avec un Space Docker sans modification : port 7860 et UID 1000. Nginx écoute sur 7860 et envoie `/` vers Streamlit et `/api/` vers FastAPI, lancé avec le préfixe `/api` pour que la documentation OpenAPI fonctionne derrière le proxy. Nginx relaie les websockets de Streamlit et accepte des requêtes un peu au-delà de la limite du batch, pour laisser l'API produire elle-même le 413. supervisord lance Nginx, uvicorn et Streamlit, et relance celui qui tombe sans arrêter les autres. Tout tourne avec l'UID 1000. Les poids de la révision épinglée sont téléchargés pendant le build (ADR-0003).

## Considered Options

- **Un conteneur par composant (docker compose)** : chaque process serait isolé, mais un Space Docker ne fait tourner qu'une image, et une seule commande Docker doit lancer toute l'application.
- **Deux ports publics, un pour l'API et un pour l'interface** : plus simple, mais l'hébergeur n'expose qu'un port, et les chemins publics de l'API changeraient avec l'hébergeur.
- **Un seul process sans superviseur** : un process qui tombe ferait tomber la démo, alors qu'on veut que les autres restent disponibles.

## Consequences

L'interface appelle l'API en interne, à une adresse donnée par une variable d'environnement, sans repasser par Nginx. Il n'y a ni authentification, ni limitation de débit, ni CORS : c'est une démo publique, et l'interface appelle l'API côté serveur. Les limites du batch (1 Mo, 1 000 lignes) se règlent par variable d'environnement (ADR-0011) ; la limite de taille de Nginx doit rester au-dessus. Un test de fumée construit l'image, la lance et vérifie que la santé répond et que `/` sert Streamlit (ADR-0013).
