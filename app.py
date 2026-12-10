"""Jour 5 — Interface de l'assistant.

    streamlit run app.py

Tout tourne en local : Ollama pour les modèles, ChromaDB pour l'index.
Prérequis : python -m scripts.ingerer puis python -m scripts.indexer.
"""

import re
import time

import streamlit as st

from rag import config, index, reponse

st.set_page_config(page_title="Assistant documentaire — qualité des données CRM", page_icon="📚",
                   layout="wide")


# ── Vérifications au démarrage ───────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def etat_systeme():
    """(message d'erreur ou None, modèles installés, nombre de morceaux indexés)"""
    try:
        import ollama
        installes = sorted(m.model for m in ollama.Client(host=config.OLLAMA_URL).list().models)
    except Exception:
        return "Ollama ne répond pas : lancez l'application Ollama.", [], 0
    try:
        n = index.collection().count()
    except Exception:
        return "Index absent : python -m scripts.ingerer puis python -m scripts.indexer", installes, 0
    return None, installes, n


@st.cache_resource(show_spinner=False)
def embedder():
    return index.embedder_ollama()


erreur, installes, n_morceaux = etat_systeme()

# ── Barre latérale : réglages ────────────────────────────────────────────
with st.sidebar:
    st.header("Réglages")
    generation = [m for m in installes if not m.startswith(("bge", "nomic", "mxbai"))]
    defaut = config.MODELE_GENERATION if config.MODELE_GENERATION in generation else (generation or [""])[0]
    modele = st.selectbox("Modèle", generation or [config.MODELE_GENERATION],
                          index=(generation.index(defaut) if defaut in generation else 0))
    mode = st.radio("Recherche", ["hybride", "vecteurs"],
                    index=0 if config.RECHERCHE == "hybride" else 1,
                    help="Hybride = sens (embeddings) + mots exacts (BM25). "
                         "Retrouve mieux les codes comme Q18.")
    k = st.slider("Extraits envoyés au modèle", 2, 10, config.TOP_K)
    montrer = st.toggle("Afficher les extraits retrouvés", value=True)
    st.divider()
    st.caption(f"{n_morceaux} morceaux indexés · embeddings {config.MODELE_EMBEDDING}")
    if st.button("Effacer la conversation"):
        st.session_state.historique = []
        st.rerun()

st.title("📚 Assistant documentaire")
st.caption("Répond aux questions sur le projet *qualité des données CRM* "
           "en citant ses sources. 100 % local, aucune donnée ne quitte la machine.")

if erreur:
    st.error(erreur)
    st.stop()

if "historique" not in st.session_state:
    st.session_state.historique = []

EXEMPLES = ["Qu'est-ce qu'un vrai contact avec un client ?",
            "Qu'est-ce que la règle Q18 ?",
            "Quelles sont les étapes d'un chargement sûr avec Data Loader ?",
            "Quels sont les seuils de score des priorités P1, P2 et P3 ?"]


REFUS = "je ne trouve pas cette information"


def afficher_sources(texte: str, passages: list[index.Resultat]):
    # Réponse + phrase de refus = le modèle a trouvé une partie seulement.
    # Le dire clairement plutôt que laisser croire qu'il se contredit.
    if REFUS in texte.lower() and len(texte) > len(REFUS) + 80:
        st.warning("Réponse partielle : la documentation ne couvre pas toute la question.")
    cites = {int(n) for n in re.findall(r"\[(\d{1,2})\]", texte)}
    if not cites and REFUS not in texte.lower():
        st.caption("⚠️ Aucune citation : vérifiez la réponse dans les extraits ci-dessous.")
    lignes = [f"**[{i}]** `{p.source}` — {p.titre}"
              for i, p in enumerate(passages, start=1) if i in cites]
    if lignes:
        st.markdown("**Sources citées**  \n" + "  \n".join(lignes))
    if montrer:
        with st.expander(f"{len(passages)} extraits retrouvés"):
            for i, p in enumerate(passages, start=1):
                d = "BM25" if p.distance != p.distance else f"distance {p.distance:.3f}"
                st.markdown(f"**[{i}]** {p.titre} · *{d}*" + (" · ✅ cité" if i in cites else ""))
                st.code(p.texte.split("\n", 1)[-1], language=None, wrap_lines=True)


# ── Historique ───────────────────────────────────────────────────────────
for tour in st.session_state.historique:
    with st.chat_message("user"):
        st.write(tour["question"])
    with st.chat_message("assistant"):
        st.markdown(tour["reponse"])
        afficher_sources(tour["reponse"], tour["passages"])
        st.caption(tour["info"])

# ── Nouvelle question ────────────────────────────────────────────────────
if not st.session_state.historique:
    colonnes = st.columns(len(EXEMPLES))
    for col, ex in zip(colonnes, EXEMPLES):
        if col.button(ex, width="stretch"):
            st.session_state.exemple = ex
            st.rerun()

question = st.chat_input("Posez une question sur le projet…") or st.session_state.pop("exemple", None)

if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        t0 = time.perf_counter()
        with st.spinner("Recherche des extraits…"):
            passages = index.chercher(question, embedder(), k=k, mode=mode)
        t1 = time.perf_counter()
        texte = st.write_stream(reponse.repondre(question, passages, modele=modele))
        info = (f"{modele} · recherche {mode} · k = {k} · "
                f"recherche {t1 - t0:.1f} s · génération {time.perf_counter() - t1:.1f} s")
        afficher_sources(texte, passages)
        st.caption(info)
    st.session_state.historique.append(
        {"question": question, "reponse": texte, "passages": passages, "info": info})
