---
status: accepted
---

# Réentraînement : une commande locale, des test sets figés, un seuil d'acceptation

La mise en production est automatique (CI puis déploiement, ADR-0013 et ADR-0014), mais rien ne l'est avant : le test set est retiré au sort à chaque entraînement, `metrics.json` est écrasé, et `tag-suggest-publish` publie un modèle moins bon sans rien dire. Avec plus de données (fichier de l'enseignant, API Stack Exchange), deux entraînements ne seraient plus comparables.

Le réentraînement devient **une seule commande, lancée à la main sur le PC**. Elle entraîne le modèle classique, évalue le modèle publié et le nouveau sur les mêmes test sets, et, si le nouveau est accepté, publie les poids, épingle les révisions et ouvre une PR. La suite ne change pas. L'interface ne permet pas de réentraîner.

- **Périmètre : le modèle classique seul.** BERT n'est pas servi en production (ADR-0014) : il n'est ni réentraîné, ni réévalué, ni modifié. Le BERT publié reste tel quel dans la révision épinglée, et `tag-suggest-train --model bert` avec sa reprise (ADR-0008) restent disponibles. L'historique des métriques garde un champ `model` par ligne.
- **Test sets figés**, jamais utilisés à l'entraînement ni à la validation : le **test historique** (les 386 posts du test set actuel) et le **test récent** (des posts récents de l'API, tirés une seule fois).
- **Seuil d'acceptation** : le F1 micro progresse sur le test récent et ne perd pas plus de 0,01 sur le test historique. Le modèle classique doit aussi tenir en mémoire sur l'offre gratuite. `--force` passe outre, et l'historique le note.
- **Données versionnées** dans un dataset **privé** du HF Hub, dont la révision est épinglée dans `models.lock.json` à côté de celle des poids. Il contient le fichier de l'enseignant, qu'on ne republie pas sans son accord.
- **Historique des métriques** versionné dans le repo : une ligne par modèle et par réentraînement, acceptée ou refusée. La fiche du modèle sur le Hub en est tirée.
- **Publication et PR** : un modèle accepté (ou `--force`, noté dans l'historique) est publié avec la fiche du repo des poids en un commit du Hub qui ne remplace que `classic/` (le BERT publié reste dans la révision épinglée), puis épinglé, noté dans l'historique, et committé seul avec l'historique sur une nouvelle branche datée dont la PR (ouverte avec `gh`) montre le tableau ancien contre nouveau. Un modèle refusé ne produit pas de PR : sa ligne reste dans l'historique local. La commande refuse de démarrer si les fichiers qu'elle committe sont déjà modifiés ou si on n'est pas sur la branche visée. `--no-publish` fait un essai sans aucune écriture.
- **Vocabulaire de tags inchangé** (les 50 tags actuels) pour ce premier réentraînement. _Remplacé par l'ADR-0017 : le vocabulaire est tiré des données, et le test récent est tiré sans filtre de tags._

## Considered Options

- **Réentraînement dans GitHub Actions** : reproductible, mais les runners gratuits n'ont pas de GPU, et la CI aurait des droits d'écriture sur le Hub (écarté par l'ADR-0013).
- **Réentraînement depuis l'interface** : écarté, le service public ne doit ni entraîner ni publier.
- **Retirer le test set au sort à chaque fois** : rien à conserver, mais aucune comparaison possible entre deux modèles.
- **Un seul test set, historique ou récent** : le premier ignore les questions d'aujourd'hui, le second rompt avec les métriques déjà publiées.
- **Recalculer le top-50** : suivrait l'évolution des tags (le fichier de l'enseignant n'a aucun exemple de 6 des 50 tags), mais changerait le contrat et la comparaison en même temps que les données. Reporté, puis remplacé par l'ADR-0017.
- **Données dans Git** : simple, mais le repo grossit à chaque collecte.

## Consequences

`lab1/artifacts/` sort du suivi Git : sinon, les nouveaux poids entreraient dans Git LFS, contre l'ADR-0003. Réentraîner demande un token du Hub (lecture des données, écriture des poids) ; la CI et le build de l'image n'en demandent toujours pas, car ils ne lisent que les poids. Un tiers qui clone le repo ne peut pas réentraîner sur les mêmes données. La publication reste manuelle et locale. Le retour arrière reste un revert de la PR.
