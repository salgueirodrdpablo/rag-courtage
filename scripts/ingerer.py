"""Jour 1 — Lit les sources, les découpe, écrit data/morceaux.jsonl.

    python -m scripts.ingerer
    python -m scripts.ingerer --taille 800 --chevauchement 100   # pour comparer
    python -m scripts.ingerer --exemples 3                       # afficher 3 morceaux au hasard
"""

import argparse
import random
import statistics
from collections import Counter

from rag import config, ingestion


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--taille", type=int, help="taille max d'un morceau (caractères)")
    p.add_argument("--chevauchement", type=int)
    p.add_argument("--exemples", type=int, default=0)
    p.add_argument("--constantes", action="store_true", help="indexer les constantes Python (défaut)")
    p.add_argument("--sans-constantes", action="store_true", help="comme aux jours 1 à 3")
    a = p.parse_args()
    if a.constantes:
        config.INDEXER_CONSTANTES = True
    if a.sans_constantes:
        config.INDEXER_CONSTANTES = False
    if a.taille:
        config.TAILLE_MORCEAU = a.taille
    if a.chevauchement is not None:
        config.CHEVAUCHEMENT = a.chevauchement

    absentes = [s for s in config.SOURCES if not s.exists()]
    for s in absentes:
        print(f"(source absente, ignorée) {s}")
    if len(absentes) == len(config.SOURCES):
        raise SystemExit("Aucune source trouvée : clonez le portfolio à côté de ce dossier "
                         "ou modifiez SOURCES dans rag/config.py.")

    fichiers = ingestion.lister_fichiers()
    morceaux = ingestion.ingerer()
    chemin = ingestion.ecrire(morceaux)
    if not morceaux:
        raise SystemExit("0 morceau : vérifiez SOURCES dans rag/config.py.")

    longueurs = [len(m.texte) for m in morceaux]
    print(f"\n{len(fichiers)} fichiers → {len(morceaux)} morceaux  ({chemin})")
    print(f"Réglages : taille {config.TAILLE_MORCEAU}, chevauchement {config.CHEVAUCHEMENT}, "
          f"constantes {'oui' if config.INDEXER_CONSTANTES else 'non'}")
    print(f"Longueur : médiane {statistics.median(longueurs):.0f}, "
          f"min {min(longueurs)}, max {max(longueurs)} caractères")
    print("Par type :", dict(Counter(m.type for m in morceaux)))
    print("\nFichiers qui donnent le plus de morceaux :")
    for src, n in Counter(m.source for m in morceaux).most_common(8):
        print(f"  {n:4}  {src}")

    for m in random.sample(morceaux, min(a.exemples, len(morceaux))):
        print("\n" + "─" * 70 + f"\n{m.source}  ·  {m.titre}  ·  {len(m.texte)} car.\n" + "─" * 70)
        print(m.texte)


if __name__ == "__main__":
    main()
