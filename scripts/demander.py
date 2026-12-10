"""Jour 2 — Poser une question à l'assistant.

    python -m scripts.demander "Pourquoi un appel sans réponse ne compte pas comme contact ?"
    python -m scripts.demander "..." --k 8 --passages     # voir les extraits retrouvés
    python -m scripts.demander                             # mode conversation (Entrée vide pour quitter)
"""

import argparse
import time

from rag import config, index, reponse


def poser(question: str, embed, k: int, montrer: bool):
    t0 = time.perf_counter()
    passages = index.chercher(question, embed, k=k)
    t_recherche = time.perf_counter() - t0

    if montrer:
        print("\nExtraits retrouvés (distance : plus petit = plus proche)")
        for i, p in enumerate(passages, start=1):
            apercu = p.texte.split("\n", 1)[-1][:110].replace("\n", " ")
            d = "  —  " if p.distance != p.distance else f"{p.distance:.3f}"   # NaN : trouvé par BM25 seul
            print(f"  [{i}] {d}  {p.titre}\n       {apercu}…")

    print()
    t1 = time.perf_counter()
    morceaux_reponse = []
    for bout in reponse.repondre(question, passages):
        morceaux_reponse.append(bout)
        print(bout, end="", flush=True)
    texte = "".join(morceaux_reponse)
    cites = {int(n) for n in __import__("re").findall(r"\[(\d{1,2})\]", texte)}
    if cites:                       # seulement les extraits cités, pas tous ceux retrouvés
        print("\n\nSources :")
        for i, p in enumerate(passages, start=1):
            if i in cites:
                print(f"  [{i}] {p.source} — {p.titre}")
    print(f"(recherche {t_recherche:.1f} s · génération {time.perf_counter() - t1:.1f} s)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?")
    p.add_argument("--k", type=int, default=config.TOP_K, help="nombre d'extraits")
    p.add_argument("--passages", action="store_true", help="afficher les extraits retrouvés")
    p.add_argument("--hybride", action="store_true")
    p.add_argument("--prompt", choices=["v1", "v2"])
    p.add_argument("--modele")
    a = p.parse_args()
    if a.hybride:
        config.RECHERCHE = "hybride"
    if a.prompt:
        config.PROMPT = a.prompt
    if a.modele:
        config.MODELE_GENERATION = a.modele

    embed = index.embedder_ollama()
    if a.question:
        poser(a.question, embed, a.k, a.passages)
        return
    while True:
        q = input("\nQuestion › ").strip()
        if not q:
            break
        poser(q, embed, a.k, a.passages)


if __name__ == "__main__":
    main()
