# Format d'artefact : un dossier par modèle avec un manifeste, ouvert par un chargeur commun

Les artefacts du lab 1 ne sont pas portables : le pickle du modèle classique ne se recharge pas hors du dossier des scripts, rien n'indique quel modèle contient un dossier, et les versions des bibliothèques ne sont notées nulle part. Un artefact est désormais un dossier par modèle avec un manifeste JSON : version du format, type de modèle (`classic` ou `bert`), vocabulaire de tags, versions des bibliothèques, date d'entraînement et commit Git. Le classique ne sauve que le pipeline scikit-learn. BERT garde le format `save_pretrained` (safetensors). Un chargeur commun prend un dossier, lit le manifeste et choisit le suggesteur d'après le type. Il vérifie la version du format, refuse une autre version mineure de scikit-learn, et vérifie que les labels de BERT correspondent au vocabulaire du manifeste. Chaque échec lève une erreur explicite.

## Considered Options

- **Deviner le modèle d'après le nom du dossier** (l'état du lab 1) : rien à écrire, mais rien ne détecte un dossier mal nommé ou un artefact incohérent.
- **Pickle de nos classes Python** : l'artefact casse dès qu'on déplace le code. Ne sauver que le pipeline scikit-learn le rend indépendant de nos classes.
- **`skops` ou ONNX** : formats plus sûrs ou plus portables, écartés du périmètre du service.
- **Accepter toute version de scikit-learn** : un pipeline chargé avec une autre version mineure peut donner des suggestions silencieusement fausses. Un refus explicite vaut mieux.

## Consequences

Le fichier de vocabulaire séparé disparaît, puisque le vocabulaire est dans le manifeste. Les rapports d'entraînement (métriques, identifiants du test set) restent. Les deux artefacts existants sont réexportés au nouveau format sans réentraînement, donc les métriques du README restent valables. Changer de version mineure de scikit-learn oblige à réexporter l'artefact classique. Le Hub héberge ces dossiers tels quels (ADR-0003).

## Amendement

Amendé par l'ADR-0017 : le pipeline d'un modèle classique réentraîné contient un classifieur de `tag_suggest` (`models.linear.SparseLogisticOvR`). Son artefact n'est plus indépendant de notre code : ce module ne se déplace pas sans réentraîner.
