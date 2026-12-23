---
status: amended by ADR-0018
---

# Modèle BERT : fine-tuning complet de bert-base-uncased avec une tête multi-label

Le second modèle doit être « un BERT » et aller plus loin que le modèle classique, surtout sur les titres où le tag n'apparaît pas littéralement. C'est le cas d'environ un tiers des posts (ex. `UITableView` → `iphone`). On fine-tune entièrement `bert-base-uncased` avec une tête de classification à 50 sorties, une sigmoïde et une loss BCE. `max_length` vaut 64, car les titres font au plus 28 mots. Les autres réglages sont lr 2e-5 pour l'encodeur, lr 1e-3 pour la tête de classification, batch 32 et 20 epochs au maximum (AdamW, warmup linéaire sur 10 % des pas puis décroissance linéaire), en gardant la meilleure epoch selon le micro-F1 de validation. L'entraînement tient sur la RTX 4060 (8 Go) de la machine de développement.

## Considered Options

- **`distilbert-base-uncased`** : environ 2 fois plus rapide, mais ce n'est pas le BERT de référence demandé. Le GPU disponible rend le gain de vitesse inutile. _Amendé par l'ADR-0018 : au réentraînement, `distilbert-base-uncased` remplace `bert-base`, entraîné sans GPU sur un runner et servi en ONNX int8 dans 512 Mo ; le réglage ci-dessus reste celui du lab 1._
- **BERT spécialisé code / Stack Overflow (ex. BERTOverflow)** : vocabulaire plus adapté, mais modèle moins standard et moins bien maintenu. Ça brouille la comparaison « classique vs BERT ».
- **lr 2e-5 partout et 5 epochs au maximum** (le réglage d'origine) : avec 3 000 titres et 50 tags rares, le modèle sous-apprend. Sur le test, il obtient un F1 micro de 0,175 et un F1 macro de 0,014 : il suggère presque toujours les tags les plus fréquents. Passer la tête, initialisée au hasard, à un lr de 1e-3 donne 0,264 en 5 epochs, et le F1 de validation monte encore. Avec 20 epochs, il plafonne vers l'epoch 14 (0,431 en validation), et le test donne un F1 micro de 0,448 et un F1 macro de 0,389.
- **BERT figé + classifieur sur les embeddings `[CLS]`** : moins cher, mais nettement moins bon que le fine-tuning en classification, et ça perd l'intérêt de la comparaison.

## Consequences

Le modèle sauvegardé (`save_pretrained`, environ 400 Mo) va dans `lab1/artifacts/bert/`. Comme il dépasse la limite de 100 Mo par fichier de GitHub, il a d'abord été versionné avec Git LFS. L'ADR-0003 le déplace ensuite sur un repo modèle du HF Hub, à une révision épinglée : après un clonage, il faut donc le télécharger avant de suggérer des tags. Le tokenizer `uncased` met les titres en minuscules, ce qui fait disparaître la casse (`Java` / `java`), sans effet sur des tags qui sont tous en minuscules.
