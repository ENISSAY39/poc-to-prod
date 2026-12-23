---
status: accepted
---

# Réentraînement dans le cloud : deux modèles jugés chacun seul, DistilBERT servi en ONNX int8

Le réentraînement de l'ADR-0016 se lance à la main sur le PC et ne concerne que le modèle classique. L'enseignant demande deux modèles différents, réentraînés tout seuls sur des données à jour. Deux contraintes pèsent : le service gratuit de Render est limité à 512 Mo (ADR-0014), où le TF-IDF prend déjà 285 à 339 Mio, et un runner gratuit de GitHub (repo public : 4 vCPU, 16 Go, pas de GPU, 6 h par job) doit tout faire, de la collecte à la PR.

Cet ADR remplace en partie l'ADR-0016 (lieu du réentraînement, périmètre, publication) et amende l'ADR-0014 (le BERT servi en ligne). Le seuil d'acceptation de F1, les test sets figés et le dataset privé de l'ADR-0016 ne changent pas, ni le vocabulaire de l'ADR-0017. L'historique des métriques change : une exécution où tout est refusé n'y écrit plus rien.

## Décision

**Où et quand**

- **Dans GitHub Actions** (`.github/workflows/retrain.yml`), le 1er du mois à 04:00 UTC et par le bouton « Run workflow », qui fait la même chose. Aucun autre déclencheur (ni push, ni PR). Le PC n'est plus nécessaire, et une machine neuve repart de l'état gardé dans le dataset privé.
- **Une PR vers `main`, mergée à la main.** Le workflow ne merge jamais : le merge déploie, et c'est l'humain qui juge, surtout un premier modèle. Avec environ 900 nouveaux posts par mois, un « strictement meilleur » peut n'être que du bruit.
- **Les données sont publiées à chaque exécution**, même après un refus et même pendant un essai : la collecte suivante reprend sans rien refaire.
- **Une PR de réentraînement encore ouverte** (branche `retrain/…` du dépôt, hors fork) arrête l'exécution en succès, après la publication des données : on ne propose pas un modèle par-dessus un autre qui attend son merge.

**Le second modèle : DistilBERT servi en ONNX int8**

- **`distilbert-base-uncased`**, sur tout le vocabulaire du dataset (environ 1 790 tags), réentraîné de zéro à chaque fois, titres groupés par longueur, 6 epochs, meilleure epoch choisie sur la validation. Avec un padding fixe, l'entraînement prendrait 10 à 14 h sur un runner (extrapolé) ; groupé par longueur, environ 2,5 h (estimé d'après 50 pas chronométrés sur un runner, données factices). Le réglage du lab 1 (ADR-0002, `bert-base-uncased`, 50 tags) reste celui de `tag-suggest-train` sur le CSV du lab.
- **Servi en ONNX int8 sans torch** (artefact `bert-onnx`, `onnxruntime` et `tokenizers`) : le TF-IDF et un DistilBERT torch ne tiennent pas ensemble dans 512 Mio, même en libérant l'autre modèle. Quantification par canal avec `reduce_range` : les réglages par défaut perdent plus d'un point de F1 micro sur le test historique.
- **Poids dans un fichier séparé** (`model.onnx.data`) : le système les projette en mémoire au lieu de les copier.
- **Paquets de 4 titres** dans le suggesteur : la mémoire d'une inférence grandit avec le paquet, des paquets de 32 dépassent 512 Mio, et sur un fil 4 va aussi vite que 8.
- **Une seule inférence à la fois dans l'API, dans l'ordre d'arrivée** (`TurnLock`, `api/deps.py`) : deux inférences simultanées, même sur deux modèles, additionneraient leurs pics. Un simple verrou laisserait le fil d'un gros batch, qui le rend puis le reprend entre deux chunks, passer devant un titre seul.
- **Télémétrie d'onnxruntime coupée** : le service n'envoie rien à l'extérieur.
- L'ancien artefact torch (`bert`) se charge toujours.

**Juger et publier**

- **Chaque modèle est jugé seul, face à son prédécesseur publié**, avec le seuil de F1 de l'ADR-0016 et **sa propre limite mémoire** : 300 Mo pour le modèle classique (inchangé), 180 Mo pour BERT (`acceptance.MEMORY_LIMITS_MB`). L'un peut être accepté et l'autre refusé. Une limite commune ferait dépendre la décision de l'un de la taille de l'autre.
- **La mémoire est le pic résident (`VmHWM` sous Linux) d'un processus neuf** qui charge l'artefact et traite 1 000 titres. Le processus de réentraînement a déjà chargé pandas et le modèle en cours d'entraînement, et le pic d'un fils de `fork` inclut celui de son parent : les deux fausseraient la mesure. Les poids projetés sont comptés, et on mesure sans limite de conteneur, qui ferait reprendre ces pages et donnerait un chiffre trop bas.
- **Un premier modèle, sans prédécesseur du même type, n'a pas de F1 à battre.** Le BERT publié (`bert-base`, 50 tags, torch) n'est pas un prédécesseur du DistilBERT. Le premier DistilBERT est accepté s'il tient sous sa limite mémoire et qu'il y a un test récent ; la PR le montre face au modèle classique et dit qu'il est à juger au merge.
- **La révision publiée vaut toujours « révision épinglée + modèles acceptés »** (`hub.publish_models`) : le dossier d'un modèle refusé est celui de la révision épinglée, pas celui de la tête du repo des poids. Les poids d'une PR fermée sans merge ne reviennent donc jamais.
- **Un seul commit du Hub et une seule PR** (branche `retrain/AAAAMMJJ-HHMMSS`) pour tous les modèles acceptés : un seul changement de `models.lock.json`, un seul déploiement. La PR note aussi le modèle refusé à côté dans l'historique des métriques ; ses poids ne sont pas publiés.
- **Tout refusé : rien n'est écrit**, ni sur le Hub, ni dans Git, ni dans l'historique local, et la commande se termine sans erreur (code 0). Le tableau ancien contre nouveau est dans le résumé de l'exécution. Sur un runner, un fichier local modifié serait perdu de toute façon.
- **Le dataset est épinglé par la PR**, avec les poids : le workflow le publie sans `--pin` et passe sa révision à `tag-suggest-retrain --dataset-revision`.
- **Avant tout entraînement**, la commande vérifie le droit d'écriture du jeton sur le repo des poids, la branche visée et les fichiers qu'elle committe, l'identité Git et un `gh` connecté : une erreur ne doit pas se découvrir après des heures d'entraînement.

**Secrets**

- **Un jeton Hugging Face à portée fine** sur les deux repos (lecture du dataset privé, écriture des poids), dans le secret `HF_TOKEN`. Trusted Publishers (OIDC) est exclu : son jeton ne couvre qu'un seul repo, alors que `tag-suggest-retrain` lit le dataset et écrit les poids dans le même processus.
- **Un environnement GitHub `retrain`, limité à la branche `main`**, porte `HF_TOKEN` et `STACKEXCHANGE_KEY` (facultatif). Chaque secret n'est donné qu'aux étapes qui s'en servent. Les poids ne sont publiés que depuis la branche par défaut ; ailleurs, le workflow ne permet que l'essai, et l'environnement `retrain`, limité à `main`, refuse de toute façon le job. La PR est ouverte avec `GITHUB_TOKEN`. La CI (`ci.yml`) reste sans jeton du Hub.

**Mise en service**

- **Render passe à `TAG_SUGGEST_MODELS=classic,bert` (changement à la main de `render.yaml`) seulement après le merge d'un DistilBERT ONNX publié** : le merge seul ne change pas les modèles servis. Le `bert/` épinglé aujourd'hui est l'ancien `bert-base` torch, qui ne tient pas en mémoire à côté du TF-IDF. D'ici là, Render ne sert que le modèle classique (ADR-0014). _Amendé le 23/12/2026 : c'est fait, le premier DistilBERT ONNX est publié et épinglé (PR #43, poids `fe04c1ba`) et Render sert `classic,bert` (ADR-0014)._

## Mesures

Indicatives : émulation Docker et machine de développement, sauf mention contraire. Rien n'a été mesuré sur Render.

| Mémoire, conteneur complet limité à 512 Mio | Résultat |
|---|---|
| TF-IDF seul | 285 à 339 Mio |
| TF-IDF + DistilBERT torch | dépassement (OOM) |
| ONNX int8, les deux chargés, code final (poids à part, paquets de 4) | 350 Mio non libérables au pire cas, aucun arrêt |
| ONNX int8 chargé à la demande | pic 450 Mio et 4 à 6 s au changement de modèle |

Pic d'un processus neuf (`VmHWM`, 1 000 titres, Linux, sans limite de conteneur) : BERT 146 à 153 Mo, d'où la limite de 180 ; classique 271 à 281 Mo pour 300. Le service complet reste normal jusqu'à +75 Mo de modèles et ralentit à +100 ; les deux limites permettent +56.

| F1 micro, top 3 | Historique (386 posts) | Récent (1 904 posts) |
|---|--:|--:|
| TF-IDF publié | 0,492 | 0,411 |
| DistilBERT fp32 | 0,488 | 0,430 |
| ONNX int8 par canal + `reduce_range` | 0,489 | 0,424 |
| ONNX int8 par défaut | 0,474 | 0,419 |

Ces scores viennent d'un entraînement au réglage de l'ADR-0002, pas exactement celui retenu. Modèle int8 : 66 Mio. Entraînement chronométré sur un vrai runner (50 pas, données factices) : 0,93 s par pas, soit environ 2,5 h estimées pour 6 epochs, pic de 2,3 Gio.

## Considered Options

- **Garder le réentraînement local (ADR-0016)** : rien à sécuriser dans le cloud, mais il dépend du PC et de quelqu'un pour le lancer chaque mois.
- **Merger la PR automatiquement** : le merge déploie ; un modèle à peine meilleur, ou un premier modèle sans prédécesseur, doit être jugé par un humain.
- **Servir DistilBERT avec torch** : ne tient pas dans 512 Mio avec le TF-IDF.
- **Charger le modèle ONNX à la demande** : même pic de mémoire, et 4 à 6 s d'attente à chaque changement.
- **Quantification int8 par défaut** : perte sur le test historique au-delà de la marge de 0,01.
- **Garder `bert-base` (ADR-0002)** : deux fois plus de couches que DistilBERT, donc plus lent à entraîner sans GPU et plus gros à servir. Le BERT publié, à 50 tags, n'est de toute façon pas réutilisable.
- **Geler 4 couches et partir des poids précédents** (environ 40 à 50 min) : secours si l'entraînement complet ne tenait pas dans le job, effet sur les scores peu mesuré.
- **Une limite mémoire commune aux deux modèles** : la décision de l'un dépendrait de la taille de l'autre.
- **Une PR par modèle** : deux changements de `models.lock.json` en conflit, et la seconde PR pourrait ramener l'ancien dossier de l'autre modèle.
- **Noter les refus dans l'historique quand tout est refusé** : il faudrait un commit ou une PR pour ne rien changer, ou un fichier local perdu avec le runner. Le résumé de l'exécution suffit.
- **Trusted Publishers (OIDC)** : un jeton par repo, alors qu'il en faut deux dans le même processus.

## Consequences

Le workflow de réentraînement écrit sur le Hub, mais la CI ne le fait toujours pas : elle n'a aucun jeton du Hub, seuls les jobs de l'environnement `retrain`, sur `main`, le reçoivent. La PR ouverte avec `GITHUB_TOKEN` ne lance sa CI qu'après un clic « Approve workflows to run ». L'environnement et ses secrets doivent exister avant la première exécution (`scripts/setup_retrain.sh` guide leur mise en place). GitHub désactive le `schedule` d'un repo public après 60 jours sans activité. Tant que l'ancien BERT est épinglé, chaque publication télécharge environ 438 Mo de plus. _Amendé le 23/12/2026 : l'ancien BERT n'est plus épinglé depuis les poids `fe04c1ba` (PR #43)._ L'image contient toujours torch (dépendance du projet, qui sert à l'ancien artefact `bert`), mais l'API ne le charge pas pour un artefact `bert-onnx`. Le retour arrière reste un revert du merge. `tag-suggest-publish` ne suit pas la règle « révision épinglée + modèles acceptés » : il commite sur la tête du repo des poids, et avec `--pin` il peut épingler l'autre modèle d'une PR jamais mergée. La marge mémoire avec les deux modèles est d'environ 60 Mio, et les scores int8 peuvent varier selon le CPU.
