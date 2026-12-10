"""Index et prompt testés sans Ollama : embedding factice par sac de mots."""
import re
import zlib

import chromadb
import pytest

from rag import config, index
from rag.ingestion import Morceau
from rag.reponse import construire_prompt


def faux_embed(textes):
    vecteurs = []
    for t in textes:
        v = [0.0] * 64
        for mot in re.findall(r"\w+", t.lower()):
            v[zlib.crc32(mot.encode()) % 64] += 1.0
        vecteurs.append(v)
    return vecteurs


@pytest.fixture
def client(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path / "chroma"))


MORCEAUX = [
    Morceau("[Contact] Un appel sans réponse NR5 ne compte pas comme contact réel.", "a.md", "Contact", "markdown"),
    Morceau("[Doublons] Deux comptes avec le même nom et la même date de naissance.", "b.md", "Doublons", "markdown"),
    Morceau("[Mineurs] Un mineur n'est jamais actif, il passe en ne pas contacter.", "c.md", "Mineurs", "markdown"),
]


def test_recherche_retrouve_le_bon_passage(client):
    index.construire(MORCEAUX, faux_embed, client=client)
    r = index.chercher("appel sans réponse contact", faux_embed, k=2, client=client)
    assert r[0].source == "a.md"
    assert r[0].distance <= r[1].distance


def test_reconstruire_ne_garde_pas_l_ancien_index(client):
    index.construire(MORCEAUX, faux_embed, client=client)
    index.construire(MORCEAUX[:1], faux_embed, client=client)
    assert client.get_collection(index.COLLECTION).count() == 1


def test_modele_different_refuse(client, monkeypatch):
    index.construire(MORCEAUX, faux_embed, client=client)
    monkeypatch.setattr(config, "MODELE_EMBEDDING", "autre-modele")
    with pytest.raises(RuntimeError):
        index.chercher("x", faux_embed, client=client)


def test_prompt_numerote_les_extraits():
    p = construire_prompt("Q ?", [index.Resultat("texte A", "a.md", "A", 0.1),
                                  index.Resultat("texte B", "b.md", "B", 0.2)])
    assert "[1] (source : a.md)\ntexte A" in p and "[2] (source : b.md)" in p
    assert p.endswith("Question : Q ?")


def test_fusion_rrf_favorise_l_accord_des_deux_classements():
    assert set(index.fusion_rrf(["a", "b", "c"], ["c", "b", "x"])[:2]) == {"b", "c"}


def test_hybride_trouve_un_code_exact(client):
    m = MORCEAUX + [Morceau("[Q18] Clients sans aucune échéance ouverte.", "d.sql", "Q18", "sql"),
                    Morceau("[Q17] Tâches au statut désactivé.", "e.sql", "Q17", "sql")]
    index.construire(m, faux_embed, client=client)
    r = index.chercher("Que dit la règle Q18 ?", faux_embed, k=2, client=client, mode="hybride")
    assert r[0].source == "d.sql"


def test_jetons_sans_accents():
    assert index.jetons("Échéance Q18, SEUIL_MINUTE") == ["echeance", "q18", "seuil_minute"]
