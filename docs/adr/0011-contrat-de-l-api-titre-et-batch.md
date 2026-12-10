# Contrat de l'API : un POST JSON pour un titre, un POST multipart pour un batch, préfixe `/api` sans version

L'API est consommée par l'interface et par des scripts de clients. Ses chemins publics sont préfixés par `/api`, sans version, et sont les mêmes quel que soit l'hébergement (ADR-0009). Quatre routes :

- **Suggestion pour un titre** (POST, corps JSON) : `title` obligatoire (1 à 150 caractères, espaces de bord retirés), `model` (défaut `classic`), `k` (1 à 10, défaut 3), `min_score` (0 à 1, défaut 0). La réponse donne le modèle, la révision des poids et les tags classés par score décroissant, chacun avec son score : au plus k tags, ceux sous le seuil retirés. Les erreurs de validation sont des 422 au format FastAPI.
- **Batch** (POST multipart) : un fichier CSV et les mêmes paramètres en champs de formulaire. UTF-8 avec ou sans BOM, séparateur `,` ou `;` détecté sur la ligne d'en-tête, colonne `title` obligatoire, autres colonnes ignorées. Les valeurs sont lues comme du texte brut, sans conversion en valeur manquante. La réponse JSON donne le modèle, la révision et une entrée par ligne (numéro de ligne, titre, tags, erreur éventuelle). Un titre vide ou trop long est une erreur sur sa ligne, et les autres lignes sont traitées. Au-delà de 1 Mo ou de 1 000 lignes, c'est un 413 (limites réglables par variable d'environnement). Sans colonne `title`, hors UTF-8 ou pour un fichier vide (aucun contenu, ou seulement des espaces), c'est un 422. Un fichier réduit à son en-tête, sans ligne de données, est un fichier valide : la réponse est un 200 avec `rows` vide, plutôt qu'un 422 « fichier vide ».
- **Santé** (GET) : 200 quand les deux modèles sont chargés.
- **Modèles** (GET) : pour chaque modèle, la révision, le vocabulaire de tags et les métriques de test.

## Considered Options

- **Titre en paramètre d'URL (GET)** : un titre contenant `c#`, `c++` ou `&` serait tronqué sans encodage particulier. Un corps JSON évite ce piège.
- **Version dans le chemin (`/api/v1/`)** : écartée du périmètre : les chemins publics restent simples, et une version pourra être ajoutée si le contrat change.
- **Traitement asynchrone des gros fichiers (file de jobs)** : écarté du périmètre. Les limites du batch bornent le travail d'une requête.
- **Lire le CSV avec les conventions par défaut de pandas** : le titre « NA » deviendrait une valeur manquante. Le texte brut évite d'écarter un titre valide, comme le tag `null` dans les données du lab.

## Consequences

Le débit de BERT sur 2 vCPU (de l'ordre de 10 à 30 s pour 1 000 titres) est une estimation à mesurer : la limite du batch pourra baisser. Le CSV du lab (9 999 lignes, format long) est refusé par le batch, et c'est voulu. L'API n'a pas de champ pour un corps de question (ADR-0004). Ajouter une version un jour changerait les chemins publics.
