"""Jour 2 — Embeddings et base vectorielle.

Un embedding transforme un texte en vecteur (1 024 nombres pour bge-m3).
Deux textes de sens proche ont des vecteurs proches, même sans mot commun :
« appel sans réponse » est proche de « NR5 - Suivi Général ».

ChromaDB stocke les vecteurs sur disque (data/chroma) et retrouve les plus
proches d'une question (distance cosinus : 0 = identique, 2 = opposé).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import chromadb

from rag import config
from rag.ingestion import Morceau

Embedder = Callable[[Sequence[str]], list[list[float]]]
COLLECTION = "projet"


def embedder_ollama(modele: str | None = None) -> Embedder:
    import ollama
    client = ollama.Client(host=config.OLLAMA_URL)
    modele = modele or config.MODELE_EMBEDDING

    def embed(textes: Sequence[str]) -> list[list[float]]:
        return [list(v) for v in client.embed(model=modele, input=list(textes)).embeddings]
    return embed


def base(chemin=None):
    return chromadb.PersistentClient(path=str(chemin or config.DOSSIER_CHROMA))


def construire(morceaux: list[Morceau], embed: Embedder, client=None,
               lot: int = 32, progression: Callable[[int, int], None] | None = None):
    """Reconstruit l'index de zéro (simple et sûr : pas de vecteurs périmés)."""
    client = client or base()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine", "modele": config.MODELE_EMBEDDING})
    for i in range(0, len(morceaux), lot):
        paquet = morceaux[i:i + lot]
        col.add(ids=[m.id for m in paquet],
                documents=[m.texte for m in paquet],
                embeddings=embed([m.texte for m in paquet]),
                metadatas=[{"source": m.source, "titre": m.titre, "type": m.type} for m in paquet])
        if progression:
            progression(min(i + lot, len(morceaux)), len(morceaux))
    return col


@dataclass
class Resultat:
    texte: str
    source: str
    titre: str
    distance: float


def chercher(question: str, embed: Embedder, k: int | None = None, client=None) -> list[Resultat]:
    client = client or base()
    col = client.get_collection(COLLECTION)
    modele_index = (col.metadata or {}).get("modele")
    if modele_index and modele_index != config.MODELE_EMBEDDING:
        raise RuntimeError(f"Index construit avec {modele_index}, config = "
                           f"{config.MODELE_EMBEDDING} : relancez scripts.indexer.")
    r = col.query(query_embeddings=embed([question]), n_results=k or config.TOP_K)
    return [Resultat(doc, meta["source"], meta["titre"], dist)
            for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]
