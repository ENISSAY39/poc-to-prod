"""Chronomètre quelques pas d'entraînement de DistilBERT sur CPU (ticket #31, étape 3).

Essai jetable : aucune donnée réelle, aucun secret, aucun accès en écriture au Hub.
Il n'y a même pas de titres : on tire seulement des LONGUEURS en jetons, d'après la
distribution mesurée sur lab1/stackoverflow_posts.csv (tokenizer distilbert-base-uncased,
CLS et SEP compris), puis des identifiants de jetons au hasard. Rien de lisible n'est donc
jamais construit, ni affiché.

Ce qui est mesuré, comme dans le ticket : DistilBERT, 1 790 étiquettes multi-label (perte BCE),
paquets formés de titres de longueurs proches (le rembourrage va jusqu'au plus long titre du
paquet, pas jusqu'à 64), AdamW, lr 5e-5. Puis on extrapole à 6 epochs.

Usage sur le runner : python scripts/chrono_distilbert.py
Essai local minuscule : python scripts/chrono_distilbert.py --tiny --steps 3 --warmup 1
"""

# ruff: noqa: E501 (essai jetable)
from __future__ import annotations

import argparse
import math
import os
import platform
import random
import statistics
import sys
import time

# Nombre de titres du CSV du lab 1 (4 609 titres distincts) qui ont chaque longueur en jetons
# (de 4 à 43). Moyenne 13,6 ; 90 % <= 21.
LENGTH_COUNTS = {
    4: 6, 5: 54, 6: 140, 7: 215, 8: 292, 9: 320, 10: 360, 11: 386, 12: 380, 13: 389,
    14: 341, 15: 312, 16: 256, 17: 209, 18: 190, 19: 167, 20: 126, 21: 130, 22: 79,
    23: 53, 24: 37, 25: 45, 26: 29, 27: 19, 28: 16, 29: 12, 30: 10, 31: 13, 32: 7,
    33: 7, 34: 3, 36: 1, 37: 1, 39: 1, 41: 1, 42: 1, 43: 1,
}  # fmt: skip

MAX_LENGTH = 64  # plafond du ticket (aucun titre réel ne le dépasse)
TAGS_PER_POST = 2.2  # moyenne mesurée sur le CSV (2,17)
VOCAB_SIZE = 30522  # vocabulaire de distilbert-base-uncased
PAD_ID, CLS_ID, SEP_ID = 0, 101, 102
JOB_LIMIT_HOURS = 6.0  # plafond d'un job sur un runner gratuit
ISSUE_RANGE_HOURS = (3.0, 4.0)  # estimation du ticket à valider


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", type=int, default=50, help="pas chronométrés (50)")
    p.add_argument("--warmup", type=int, default=5, help="pas d'échauffement non comptés (5)")
    p.add_argument("--batch-size", type=int, default=32, help="titres par paquet (32, comme l'ADR-0002)")
    p.add_argument("--labels", type=int, default=1790, help="nombre de tags (1790)")
    p.add_argument("--posts", type=int, default=51000, help="posts d'entraînement du réentraînement (51000)")
    p.add_argument("--epochs", type=int, default=6, help="epochs à extrapoler (6)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiny", action="store_true", help="modèle minuscule aléatoire, pour tester le script (rapide)")
    return p.parse_args()


# ---------------------------------------------------------------- machine

def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "inconnu"


def usable_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # pas sous Linux
        return os.cpu_count() or 1


def total_ram_gib() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return None


def peak_rss_mib() -> float | None:
    """Pic de mémoire résidente du processus (Linux : VmHWM). None ailleurs."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


# ---------------------------------------------------------------- données factices

def make_batches(rng: random.Random, posts: int, batch_size: int):
    """Longueurs tirées de la distribution réelle, triées, coupées en paquets, paquets mélangés.

    Reproduit les « titres groupés par longueur » : le rembourrage d'un paquet ne dépasse
    pas son plus long titre. Retourne la liste des paquets (liste de longueurs).
    """
    lengths = sorted(
        min(n, MAX_LENGTH)
        for n in rng.choices(list(LENGTH_COUNTS), weights=list(LENGTH_COUNTS.values()), k=posts)
    )
    batches = [lengths[i : i + batch_size] for i in range(0, len(lengths), batch_size)]
    rng.shuffle(batches)
    return batches


def tensors_for(batch: list[int], labels: int, vocab: int, torch, rng: random.Random):
    width = max(batch)
    ids = torch.full((len(batch), width), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, n in enumerate(batch):
        body = [rng.randrange(1000, vocab) for _ in range(n - 2)]
        ids[row, :n] = torch.tensor([CLS_ID % vocab, *body, SEP_ID % vocab])
        mask[row, :n] = 1
    targets = torch.zeros((len(batch), labels))
    for row in range(len(batch)):
        count = max(1, round(rng.gauss(TAGS_PER_POST, 1.0)))
        for tag in rng.sample(range(labels), min(count, labels)):
            targets[row, tag] = 1.0
    return ids, mask, targets


# ---------------------------------------------------------------- modèle

def build_model(args, torch):
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    if args.tiny:
        config = DistilBertConfig(
            vocab_size=2000, dim=32, n_layers=1, n_heads=2, hidden_dim=64,
            num_labels=args.labels, problem_type="multi_label_classification",
        )  # fmt: skip
        return DistilBertForSequenceClassification(config), config.vocab_size
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=args.labels,
        problem_type="multi_label_classification",  # perte BCE avec cibles flottantes
    )
    return model, model.config.vocab_size


# ---------------------------------------------------------------- programme

def main() -> int:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # accents corrects même sur une console non UTF-8
    import torch

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    cores = usable_cores()
    threads = torch.get_num_threads()
    ram = total_ram_gib()
    env_lines = [
        ("Mode", "TINY (modèle minuscule, chiffres sans valeur)" if args.tiny else "distilbert-base-uncased"),
        ("CPU", cpu_model()),
        ("Cœurs vus par le runner", f"{cores} (os.cpu_count : {os.cpu_count()}), fils torch : {threads}"),
        ("RAM", f"{ram:.1f} Gio" if ram else "inconnue"),
        ("Python / torch", f"{platform.python_version()} / {torch.__version__}"),
        ("Réglages", f"paquet {args.batch_size}, lr {args.lr}, {args.labels} étiquettes, AdamW, BCE"),
    ]
    for name, value in env_lines:
        print(f"{name} : {value}", flush=True)

    model, vocab = build_model(args, torch)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    # Paquets d'un epoch complet ; on en tire quelques-uns, régulièrement espacés dans l'ordre des
    # longueurs : leur longueur moyenne est celle de l'epoch (sinon un tirage chanceux fausse tout).
    epoch_batches = make_batches(rng, args.posts, args.batch_size)
    by_width = sorted(epoch_batches, key=max)
    wanted = args.warmup + args.steps
    picks = [by_width[int(i * (len(by_width) - 1) / max(wanted - 1, 1))] for i in range(wanted)]
    rng.shuffle(picks)
    epoch_width = statistics.fmean(max(b) for b in epoch_batches)
    timed_width = statistics.fmean(max(b) for b in picks[args.warmup :])

    def train_step(batch: list[int]) -> float:
        ids, mask, targets = tensors_for(batch, args.labels, vocab, torch, rng)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, attention_mask=mask).logits
        loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()
        return time.perf_counter() - start

    print(f"Échauffement : {args.warmup} pas non comptés", flush=True)
    for batch in picks[: args.warmup]:
        train_step(batch)

    durations: list[float] = []
    for number, batch in enumerate(picks[args.warmup :], start=1):
        durations.append(train_step(batch))
        if number % 10 == 0 or number == args.steps:
            print(f"  pas {number}/{args.steps} : {durations[-1]:.2f} s", flush=True)

    # Un paquet au pire cas (32 titres de 64 jetons), hors chronométrage : pour le pic mémoire.
    worst_time = train_step([MAX_LENGTH] * args.batch_size)

    # Validation : passage avant seul, paquets de 64, quelques paquets réguliers.
    model.eval()
    eval_batches = make_batches(rng, 640, 64)[:5]
    eval_times = []
    with torch.no_grad():
        for batch in eval_batches:
            ids, mask, _ = tensors_for(batch, args.labels, vocab, torch, rng)
            start = time.perf_counter()
            model(input_ids=ids, attention_mask=mask)
            eval_times.append(time.perf_counter() - start)
    rss = peak_rss_mib()

    median = statistics.median(durations)
    mean = statistics.fmean(durations)
    steps_per_epoch = math.ceil(args.posts / args.batch_size)
    val_posts = round(args.posts * 5655 / 50833)  # part de validation du dataset actuel
    eval_per_post = statistics.fmean(eval_times) / 64
    eval_epoch = eval_per_post * val_posts

    def hours(step_seconds: float) -> float:
        return args.epochs * (steps_per_epoch * step_seconds + eval_epoch) / 3600

    est_median, est_mean = hours(median), hours(mean)
    est_slow = hours(mean * 1.3)  # marge : runner partagé, voisins bruyants
    if est_mean > JOB_LIMIT_HOURS:
        verdict = f"DÉPASSE la limite de {JOB_LIMIT_HOURS:g} h d'un job"
    elif est_mean > ISSUE_RANGE_HOURS[1]:
        verdict = f"au-dessus de l'estimation du ticket ({ISSUE_RANGE_HOURS[0]:g} à {ISSUE_RANGE_HOURS[1]:g} h), sous la limite de {JOB_LIMIT_HOURS:g} h"
    elif est_mean >= ISSUE_RANGE_HOURS[0]:
        verdict = "dans l'estimation du ticket"
    else:
        verdict = "sous l'estimation du ticket (plus rapide que prévu)"

    rows = [
        ("Pas chronométrés", f"{args.steps} (après {args.warmup} d'échauffement)"),
        ("Secondes par pas, médiane", f"{median:.2f}"),
        ("Secondes par pas, moyenne", f"{mean:.2f} (min {min(durations):.2f}, max {max(durations):.2f})"),
        ("Pas par seconde", f"{1 / mean:.2f}"),
        ("Longueur moyenne du rembourrage", f"{timed_width:.1f} jetons sur les pas mesurés, {epoch_width:.1f} sur un epoch entier"),
        ("Pas pire cas (32 x 64 jetons)", f"{worst_time:.2f} s"),
        ("Validation (avant seul)", f"{eval_per_post * 1000:.1f} ms par titre, {eval_epoch:.0f} s par epoch ({val_posts} titres)"),
        ("Pic de mémoire (RSS)", f"{rss:.0f} Mio" if rss else "non mesuré hors Linux"),
        ("Posts d'entraînement supposés", f"{args.posts} soit {steps_per_epoch} pas par epoch"),
        (f"Extrapolation {args.epochs} epochs, moyenne", f"{est_mean:.1f} h"),
        (f"Extrapolation {args.epochs} epochs, médiane", f"{est_median:.1f} h"),
        ("Avec 30 % de marge (runner partagé)", f"{est_slow:.1f} h"),
        ("Verdict", verdict),
    ]  # fmt: skip
    if args.tiny:
        rows.insert(0, ("ATTENTION", "essai --tiny : ces temps ne disent rien du vrai DistilBERT"))

    print("\n--- Résultat ---")
    for name, value in rows:
        print(f"{name} : {value}")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("## Chronométrage de DistilBERT sur le runner\n\n| Machine | |\n|---|---|\n")
            for name, value in env_lines:
                f.write(f"| {name} | {value} |\n")
            f.write("\n| Mesure | Valeur |\n|---|---|\n")
            for name, value in rows:
                f.write(f"| {name} | {value} |\n")
            f.write(
                "\nTitres factices : seules des longueurs en jetons sont tirées, d'après le CSV du lab 1. "
                "Extrapolation = epochs x (pas par epoch x secondes par pas + validation).\n"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
