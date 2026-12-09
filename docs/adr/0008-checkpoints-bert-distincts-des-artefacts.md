# Entraînement de BERT : des checkpoints à chaque epoch, distincts des artefacts

L'entraînement de BERT dure 20 epochs au maximum (ADR-0002) et ne peut pas reprendre après une interruption. À chaque epoch, l'entraînement écrit un checkpoint « dernier » (poids, état de l'optimiseur et du scheduler, numéro d'epoch, états aléatoires dont celui du DataLoader, historique de validation) et, quand le F1 micro de validation progresse, un checkpoint « meilleur » (poids seulement). Une option de reprise repart du dernier checkpoint. L'artefact final est produit à partir du meilleur checkpoint, ce qui garde la meilleure epoch de validation. Les checkpoints sont ignorés par Git et jamais déployés : un checkpoint sert à reprendre un entraînement, un artefact sert à suggérer des tags (ADR-0007).

## Considered Options

- **Aucun checkpoint** (l'état actuel) : une interruption fait perdre tout l'entraînement.
- **Sauver seulement les poids à chaque epoch** : on évite de perdre les poids, mais sans état de l'optimiseur, du scheduler et des états aléatoires, une reprise ne donne pas le même résultat qu'un entraînement d'une traite.
- **Versionner ou déployer les checkpoints** : ils embarquent l'état de l'optimiseur et sont donc plus lourds qu'un artefact, et on risquerait de confondre checkpoint et artefact.

## Consequences

Une reprise doit donner les mêmes poids qu'un entraînement d'une traite, aux écarts numériques du GPU près ; un test vérifie cette propriété (ADR-0013). Le modèle classique n'a pas de checkpoint. Le dossier des checkpoints est dans `.gitignore`.
