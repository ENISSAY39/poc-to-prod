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
Le suggesteur fondé sur un BERT pré-entraîné, fine-tuné sur les posts. Au lab 1, un `bert-base` sur 50 tags ; au réentraînement, un DistilBERT sur tout le vocabulaire, servi en ONNX int8.
_Avoid_: modèle avancé, transformer, modèle ONNX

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
L'entraînement de nouveaux modèles, classique et BERT, sur des données plus nombreuses ou plus récentes, chacun comparé à son prédécesseur avant de le remplacer. Il tourne chaque mois, ou à la main, dans le cloud, jamais depuis l'interface ; les modèles acceptés arrivent dans une seule PR de réentraînement, dont le merge, fait à la main, déploie.
_Avoid_: mise à jour du modèle, retraining

**Exécution**:
Un passage du réentraînement, mensuel ou lancé à la main : collecte, publication des données, puis entraînement, décision et, si un modèle est accepté, PR de réentraînement. Les données sont publiées à chaque exécution, même quand tout est refusé.
_Avoid_: run, job, lancement

**Essai**:
Une exécution, ou un réentraînement lancé en local, qui entraîne et compare sans publier de poids ni proposer de PR. Dans le workflow, les données sont quand même publiées ; en local, rien ne l'est.
_Avoid_: dry run, test

**PR de réentraînement**:
La pull request vers `main` qui propose les modèles acceptés d'une exécution, sur une branche `retrain/…`. Tant qu'elle est ouverte, les exécutions suivantes publient les données mais n'entraînent rien.
_Avoid_: PR automatique

**Dataset**:
Les posts préparés pour le réentraînement : entraînement, validation, test historique et test récent, restreints au vocabulaire de tags tiré de son entraînement, sans doublon. Sa révision est une empreinte de son contenu, notée dans le manifeste des artefacts entraînés dessus ; il est publié dans un dataset privé du HF Hub, dont le commit épinglé dans `models.lock.json` désigne les fichiers à télécharger.
_Avoid_: corpus, jeu de données

**Test historique**:
Le test set figé du premier entraînement. Il permet de comparer un nouveau modèle à tous les précédents.
_Avoid_: ancien test

**Réserve**:
Une part des nouveaux posts de l'API (20 % par défaut), tenue hors de l'entraînement, de la validation et du vocabulaire, pour renouveler un jour le test récent à la main. Un post réservé le reste quand d'autres arrivent.
_Avoid_: holdout, posts mis de côté

**Test récent**:
Un test set figé d'environ 2 000 posts des 12 derniers mois, issus de l'API Stack Exchange et tirés une seule fois, quels que soient leurs tags. Il mesure un modèle sur les questions d'aujourd'hui ; un post sans aucun tag du vocabulaire n'y est pas noté.
_Avoid_: nouveau test

**Seuil d'acceptation**:
La condition qu'un nouveau modèle doit remplir pour être publié à la place de son prédécesseur : mieux sur le test récent, presque aussi bien sur le test historique, et sous sa limite mémoire. Chaque modèle y est jugé seul. Sans rapport avec le seuil de score d'une suggestion.
_Avoid_: quality gate, seuil

**Limite mémoire**:
Le pic de mémoire qu'un modèle seul ne doit pas dépasser pour être accepté, une par modèle, mesuré dans un processus neuf qui traite 1 000 titres. Ensemble, les limites doivent garder le service, avec les deux modèles, sous la mémoire de l'hébergement gratuit.
_Avoid_: plafond mémoire, budget mémoire

**Fiche du modèle**:
Le `README.md` du repo des poids sur le HF Hub : les métriques du modèle sur les deux test sets, la date et la révision de ses données, l'historique des réentraînements. Elle est générée à chaque publication, d'après l'historique des métriques, dans le même commit que les poids.
_Avoid_: model card (sauf pour parler du Hub), documentation

**Modèle publié**:
Un modèle de la révision épinglée dans `models.lock.json`. Il est réévalué sur les deux test sets avant chaque comparaison, ses métriques publiées ne sont pas reprises telles quelles.
_Avoid_: ancien modèle, modèle de production

**Prédécesseur**:
Le modèle publié du même type qu'un nouveau modèle, celui qu'il doit battre. Le `bert-base` du lab 1 n'est pas le prédécesseur d'un DistilBERT.
_Avoid_: ancien modèle, baseline

**Premier modèle**:
Un nouveau modèle sans prédécesseur. Aucun seuil de F1 ne s'applique : il est accepté s'il tient sous sa limite mémoire et qu'un test récent existe ; il est montré face au modèle classique et jugé au merge de la PR de réentraînement.
_Avoid_: modèle initial

**Révision publiée**:
La révision du repo des poids créée par une exécution : la révision épinglée, où seuls les modèles acceptés sont remplacés. Les poids d'une PR de réentraînement fermée sans merge n'y reviennent jamais.
_Avoid_: dernière révision, tête du repo

**Historique des métriques**:
La liste, versionnée dans le repo (`metrics-history.jsonl`), des métriques des modèles réentraînés : une ligne JSON par modèle et par exécution qui publie, complétée en ajout seulement. Un modèle refusé n'y figure qu'à côté d'un modèle accepté, dans la même PR de réentraînement ; une exécution où tout est refusé n'écrit rien.
_Avoid_: log, journal

**Manifeste**:
Le fichier qui décrit le contenu d'un artefact : type de modèle, vocabulaire de tags et provenance de l'entraînement.
_Avoid_: métadonnées, config
