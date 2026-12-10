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
        return [list(v) for v in client.embed(model=modele, input=list(textes),
                                              keep_alive=config.KEEP_ALIVE).embeddings]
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


def collection(client=None):
    """La collection, après avoir vérifié qu'elle a été construite avec le
    modèle d'embedding de la config (sinon les vecteurs sont incomparables)."""
    col = (client or base()).get_collection(COLLECTION)
    modele_index = (col.metadata or {}).get("modele")
    if modele_index and modele_index != config.MODELE_EMBEDDING:
        raise RuntimeError(f"Index construit avec {modele_index}, config = "
                           f"{config.MODELE_EMBEDDING} : relancez scripts.indexer.")
    return col


def chercher(question: str, embed: Embedder, k: int | None = None, client=None,
             mode: str | None = None) -> list[Resultat]:
    """mode "vecteurs" (défaut du jour 2) ou "hybride" (jour 4)."""
    mode = mode or config.RECHERCHE
    if mode == "hybride":
        return chercher_hybride(question, embed, k or config.TOP_K, client)
    return chercher_vecteurs(question, embed, k, client)


def chercher_vecteurs(question: str, embed: Embedder, k: int | None = None, client=None) -> list[Resultat]:
    col = collection(client)
    r = col.query(query_embeddings=embed([question]), n_results=k or config.TOP_K)
    return [Resultat(doc, meta["source"], meta["titre"], dist)
            for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


# ── Recherche hybride (jour 4) ───────────────────────────────────────────
# Les embeddings captent le SENS mais confondent les codes (Q17 ≈ Q18) et
# lisent mal les tableaux. BM25 compte les MOTS exacts (« nommage »,
# « Q18 », « SEUIL_MINUTE ») mais ignore les synonymes. On prend les
# meilleurs candidats des deux, puis on fusionne les classements :
#
#   RRF (Reciprocal Rank Fusion) : score = Σ 1 / (60 + rang)
#
# Un passage bien classé par les DEUX méthodes passe devant. On fusionne
# des rangs et pas des scores, parce qu'une distance cosinus et un score
# BM25 ne sont pas sur la même échelle.

import re as _re
import unicodedata as _ud

RRF_K = 60
_bm25_cache: dict = {}


def jetons(texte: str) -> list[str]:
    t = _ud.normalize("NFKD", texte.lower())
    t = "".join(c for c in t if not _ud.combining(c))
    return [m for m in _re.findall(r"[a-z0-9_]+", t) if len(m) > 1 or m.isdigit()]


def _bm25(client):
    """Index BM25 construit depuis les morceaux stockés dans Chroma (même
    corpus que les vecteurs, aucune source de vérité en double)."""
    from rank_bm25 import BM25Okapi
    col = client.get_collection(COLLECTION)
    cle = (id(client), col.count())
    if cle not in _bm25_cache:
        tout = col.get(include=["documents", "metadatas"])
        _bm25_cache.clear()
        _bm25_cache[cle] = (BM25Okapi([jetons(d) for d in tout["documents"]]), tout)
    return _bm25_cache[cle]


def fusion_rrf(*classements: list[str]) -> list[str]:
    scores: dict[str, float] = {}
    for classement in classements:
        for rang, ident in enumerate(classement, start=1):
            scores[ident] = scores.get(ident, 0.0) + 1 / (RRF_K + rang)
    return sorted(scores, key=lambda i: -scores[i])


def chercher_hybride(question: str, embed: Embedder, k: int, client=None) -> list[Resultat]:
    client = client or base()
    n = config.CANDIDATS_HYBRIDE
    col = collection(client)
    v = col.query(query_embeddings=embed([question]), n_results=min(n, col.count()))
    ids_vect = v["ids"][0]
    distances = dict(zip(ids_vect, v["distances"][0]))

    bm25, tout = _bm25(client)
    scores = bm25.get_scores(jetons(question))
    ordre = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
    ids_bm25 = [tout["ids"][i] for i in ordre if scores[i] > 0]

    par_id = {i: (d, m) for i, d, m in zip(tout["ids"], tout["documents"], tout["metadatas"])}
    return [Resultat(par_id[i][0], par_id[i][1]["source"], par_id[i][1]["titre"],
                     distances.get(i, float("nan")))
            for i in fusion_rrf(ids_vect, ids_bm25)[:k]]
