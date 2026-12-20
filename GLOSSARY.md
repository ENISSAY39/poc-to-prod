# Suggestion de tags Stack Overflow

Suggérer automatiquement des tags pour une question Stack Overflow, à partir de son titre.

## Language

**Post**:
Une question Stack Overflow, identifiée par son `post_id`, avec un titre et de 1 à 5 tags.
_Avoid_: question, ligne, exemple

**Titre**:
Le texte court (environ 8 mots) d'un post. C'est la seule entrée disponible pour la suggestion.
_Avoid_: question, texte, body

**Tag**:
Un libellé Stack Overflow attaché à un post (ex. `c#`, `asp.net-mvc`, `null`). Un post en porte plusieurs, sans hiérarchie entre eux.
_Avoid_: label, catégorie, classe

**Tag principal**:
Le tag en `tag_position = 0` d'un post. Il n'est pas utilisé comme cible.

**Vocabulaire de tags**:
L'ensemble des tags qu'un modèle sait suggérer ; les autres sont hors vocabulaire. Sa taille dépend des données : au lab 1, les K tags les plus fréquents (K = 50 par défaut) ; au réentraînement, tous les tags qui ont assez de posts d'entraînement (au moins 10 par défaut), sauf les tags qui disent le type de la question et non son sujet (`advice`, `best-practices`, `tooling-recommendation`). Il est noté dans le manifeste de chaque artefact.
_Avoid_: classes, label set

**Suggestion**:
La liste classée d'au plus k tags du vocabulaire jugés les plus probables pour un titre, chacun avec son score (k = 3 par défaut). Les tags dont le score est sous le seuil choisi en sont retirés.
_Avoid_: prédiction, recommandation

**Batch**:
Un fichier de titres soumis d'un coup, qui reçoit une suggestion par titre. Sans rapport avec la taille de batch de l'entraînement de BERT, qui est un réglage du modèle.
_Avoid_: lot, fichier de posts

**Mode utilisateur**:
L'affichage par défaut de l'interface : un titre à saisir, 3 tags suggérés avec leur score, rien d'autre.
_Avoid_: mode simple, mode lambda

**Mode développeur**:
L'affichage complet de l'interface, avec le choix du modèle, de k et du seuil, la comparaison, les métriques de test, la révision des poids et l'envoi d'un batch. Le visiteur le choisit lui-même, sans connexion.
_Avoid_: mode avancé, mode admin

**Modèle classique**:
Le suggesteur de référence, fondé sur des représentations de mots sans pré-entraînement.
_Avoid_: baseline (comme nom propre), modèle simple

**Modèle BERT**:
Le suggesteur fondé sur un BERT pré-entraîné, fine-tuné sur les posts.
_Avoid_: modèle avancé, transformer

**Artefact**:
Un modèle entraîné et figé, avec son vocabulaire de tags et sa provenance : la forme sous laquelle un modèle est servi.
_Avoid_: checkpoint, modèle sauvegardé

**Checkpoint**:
L'état d'un entraînement du modèle BERT à la fin d'une epoch, de quoi le reprendre là où il s'est arrêté. Un checkpoint n'est jamais servi.
_Avoid_: artefact, sauvegarde

**Suggesteur**:
Un objet qui, pour une liste de titres, produit une suggestion par titre. Le modèle classique et le modèle BERT en sont deux réalisations.
_Avoid_: prédicteur, moteur

**Réentraînement**:
L'entraînement d'un nouveau modèle classique sur des données plus nombreuses ou plus récentes, comparé au modèle publié avant de le remplacer. Il se lance à la main, jamais depuis l'interface ; si le modèle est accepté, la commande le publie, épingle sa révision et ouvre une pull request dont le merge déploie. Le modèle BERT n'est pas réentraîné : il n'est pas servi en production.
_Avoid_: mise à jour du modèle, retraining

**Dataset**:
Les posts préparés pour le réentraînement : entraînement, validation, test historique et test récent, restreints au vocabulaire de tags tiré de son entraînement, sans doublon. Sa révision est une empreinte de son contenu, notée dans le manifeste des artefacts entraînés dessus ; il est publié dans un dataset privé du HF Hub, dont le commit épinglé dans `models.lock.json` désigne les fichiers à télécharger.
_Avoid_: corpus, jeu de données

**Test historique**:
Le test set figé du premier entraînement. Il permet de comparer un nouveau modèle à tous les précédents.
_Avoid_: ancien test

**Test récent**:
Un test set figé d'environ 2 000 posts des 12 derniers mois, issus de l'API Stack Exchange et tirés une seule fois, quels que soient leurs tags. Il mesure un modèle sur les questions d'aujourd'hui ; un post sans aucun tag du vocabulaire n'y est pas noté.
_Avoid_: nouveau test

**Seuil d'acceptation**:
La condition qu'un nouveau modèle doit remplir pour être publié à la place du modèle en cours. Sans rapport avec le seuil de score d'une suggestion.
_Avoid_: quality gate, seuil

**Fiche du modèle**:
Le `README.md` du repo des poids sur le HF Hub : les métriques du modèle sur les deux test sets, la date et la révision de ses données, l'historique des réentraînements. Elle est générée à chaque publication, d'après l'historique des métriques, dans le même commit que les poids.
_Avoid_: model card (sauf pour parler du Hub), documentation

**Modèle publié**:
Le modèle classique de la révision épinglée dans `models.lock.json`, celui qu'un nouveau modèle doit battre (le BERT publié n'est pas concerné, voir **Réentraînement**). Il est réévalué sur les deux test sets avant chaque comparaison, ses métriques publiées ne sont pas reprises telles quelles.
_Avoid_: ancien modèle, modèle de production

**Historique des métriques**:
La liste, versionnée dans le repo (`metrics-history.jsonl`), des métriques de chaque modèle réentraîné, accepté ou refusé : une ligne JSON par modèle et par réentraînement, complétée en ajout seulement.
_Avoid_: log, journal

**Manifeste**:
Le fichier qui décrit le contenu d'un artefact : type de modèle, vocabulaire de tags et provenance de l'entraînement.
_Avoid_: métadonnées, config
