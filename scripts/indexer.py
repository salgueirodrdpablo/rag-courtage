"""Jour 2 — Calcule les embeddings des morceaux et construit l'index.

    python -m scripts.ingerer        (d'abord, si les sources ont changé)
    python -m scripts.indexer
"""

import time

from rag import config, index, ingestion


def main():
    if not config.FICHIER_MORCEAUX.exists():
        raise SystemExit("data/morceaux.jsonl absent : lancez d'abord python -m scripts.ingerer")
    morceaux = ingestion.lire()
    print(f"{len(morceaux)} morceaux · modèle {config.MODELE_EMBEDDING} · "
          f"index {config.DOSSIER_CHROMA}")
    t0 = time.perf_counter()
    index.construire(morceaux, index.embedder_ollama(),
                     progression=lambda f, t: print(f"\r  {f}/{t}", end="", flush=True))
    print(f"\nIndex construit en {time.perf_counter() - t0:.0f} s.")


if __name__ == "__main__":
    main()
