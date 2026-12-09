# Poids des modèles : un repo modèle public sur le HF Hub, téléchargé au build de l'image

Les deux artefacts (le modèle BERT, 438 Mo, et le modèle classique, 25 Mo) étaient versionnés avec Git LFS dans le repo GitHub (ADR-0002). Pour le déploiement, on les publie sur un repo modèle public du HF Hub, avec un dossier par modèle, et le repo GitHub épingle la révision du Hub à déployer : un commit du code désigne ainsi toujours la même version des poids. L'image Docker télécharge cette révision pendant son build. Les poids font donc partie de l'image, et le démarrage du conteneur ne dépend pas du Hub. Trois contraintes, relevées en décembre 2026, motivent ce choix. Le quota LFS gratuit de GitHub est de 10 Gio de bande passante par mois, et chaque job de CI qui récupère les poids en consomme environ 465 Mo. Hugging Face recommande de ne mettre que du code dans un Space. Enfin, le disque d'un Space est effacé à chaque redémarrage.

## Considered Options

- **Git LFS comme seule source** : rien ne change à l'entraînement, mais la CI épuise vite le quota LFS. De plus, chaque déploiement recopie les poids dans le repo du Space, ce que HF déconseille (des utilisateurs signalent un plafond d'environ 1 Go par repo de Space).
- **Téléchargement au démarrage du conteneur** : l'image est plus légère, mais les poids sont retéléchargés à chaque redémarrage du Space, réveils compris, et le conteneur ne démarre pas si le Hub est indisponible.
- **Git LFS pour le développement et le Hub pour le déploiement** : le repo reste utilisable dès le clonage, mais il y a deux copies des poids à synchroniser.
- **Repo modèle privé** : il faudrait fournir un token pendant le build, alors que les données d'entraînement sont publiques.

## Consequences

Après un entraînement, une commande du package publie l'artefact sur le Hub, puis on épingle la nouvelle révision dans le repo GitHub. Un clone ne suffit plus pour suggérer des tags : il faut d'abord télécharger la révision épinglée. La CI n'utilise plus Git LFS. L'historique LFS existant reste tel quel, mais les nouveaux poids n'y entrent plus. Changer de modèle demande de reconstruire l'image. Si le Space est finalement un Space Gradio, sans Dockerfile, `preload_from_hub` télécharge la même révision pendant le build du Space.
