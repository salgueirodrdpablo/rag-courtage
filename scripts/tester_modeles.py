"""Jour 1 — Compare les modèles locaux : vitesse et qualité à l'œil, SANS RAG.

    ollama pull qwen2.5:7b       (puis les autres de MODELES_A_COMPARER)
    python -m scripts.tester_modeles
    python -m scripts.tester_modeles --modeles qwen2.5:3b llama3.2:3b

Le but : voir ce qu'un modèle répond quand il ne connaît PAS vos documents.
Il invente (hallucine) — c'est exactement ce que le RAG va corriger.
Gardez cette sortie : c'est le « avant » de votre README.
"""

import argparse
import time

import ollama

from rag import config

QUESTIONS = [
    "Dans un CRM de courtier, qu'est-ce qu'un « vrai contact » avec un client ?",
    "Pourquoi un appel sans réponse ne devrait-il pas compter comme contact ?",
    "Qu'est-ce que la règle Q18 du projet de qualité des données ?",   # piège : il ne peut pas savoir
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modeles", nargs="+", default=config.MODELES_A_COMPARER)
    a = p.parse_args()

    client = ollama.Client(host=config.OLLAMA_URL)
    installes = {m.model for m in client.list().models}
    print("Modèles installés :", ", ".join(sorted(installes)) or "aucun")

    for modele in a.modeles:
        if modele not in installes and f"{modele}:latest" not in installes:
            print(f"\n✗ {modele} absent — ollama pull {modele}")
            continue
        print("\n" + "═" * 70 + f"\n{modele}\n" + "═" * 70)
        for q in QUESTIONS:
            t0 = time.perf_counter()
            r = client.chat(model=modele, messages=[{"role": "user", "content": q}],
                            options={"temperature": 0})
            duree = time.perf_counter() - t0
            n = r.eval_count or 0
            vitesse = n / (r.eval_duration / 1e9) if r.eval_duration else 0
            print(f"\n» {q}\n  [{duree:.1f} s · {n} tokens · {vitesse:.0f} tokens/s]")
            print("  " + r.message.content.strip().replace("\n", "\n  ")[:900])


if __name__ == "__main__":
    main()
