"""Réglages du projet. Tout ce qui se change souvent est ici, nulle part ailleurs."""

from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent

# ── Sources ──────────────────────────────────────────────────────────────
# Dossiers à indexer. Par défaut : le portfolio cloné à côté de ce dépôt.
#   Documents/
#     courtage-qualite-donnees/   ← git clone du portfolio
#     rag-courtage/               ← ce dépôt
# Ajoutez d'autres dossiers ici (ex. RACINE / "sources" pour des exports Markdown).
def _trouver_portfolio() -> Path:
    """Premier emplacement plausible du portfolio (un clone imbriqué
    courtage-qualite-donnees/courtage-qualite-donnees est aussi accepté)."""
    candidats = [RACINE.parent / "courtage-qualite-donnees",
                 RACINE.parent / "stage_data_portfolio" / "courtage-qualite-donnees",
                 RACINE.parent / "stage" / "courtage-qualite-donnees"]
    for c in candidats:
        for d in (c / c.name, c):
            if (d / "README.md").exists():
                return d
    return candidats[0]


SOURCES = [
    _trouver_portfolio(),       # ou un chemin fixe : Path(r"C:\...\courtage-qualite-donnees")
    RACINE / "sources",
]
EXTENSIONS = {".md", ".py", ".sql"}
DOSSIERS_IGNORES = {".git", ".venv", "venv", "__pycache__", "data", "reports",
                    "backups", "logs", "models", "tableau", "node_modules"}

# ── Découpage ────────────────────────────────────────────────────────────
# En caractères (≈ 4 caractères par token en français).
TAILLE_MORCEAU = 1200
CHEVAUCHEMENT = 200
TAILLE_MIN = 80          # un morceau plus court est fusionné au précédent
# Indexer aussi les constantes Python (REGLES, SEUIL_MINUTE = 20…) : les
# définitions exactes sont souvent dans le code. Jour 4 : +7 points de justesse.
INDEXER_CONSTANTES = True

# ── Modèles (Ollama) ─────────────────────────────────────────────────────
# 127.0.0.1 et non localhost : sous Windows, « localhost » essaie d'abord IPv6 (::1),
# qu'Ollama n'écoute pas, et attend environ 2 s avant de passer en IPv4 (jour 6).
OLLAMA_URL = "http://127.0.0.1:11434"
MODELE_EMBEDDING = "bge-m3"
MODELE_GENERATION = "qwen2.5:7b"     # moins de 16 Go de RAM : "qwen2.5:3b"
MODELES_A_COMPARER = ["qwen2.5:7b", "mistral:7b", "llama3.2:3b"]

# ── Recherche et génération ──────────────────────────────────────────────
TOP_K = 5                # extraits envoyés au modèle
NUM_CTX = 8192           # fenêtre de contexte demandée à Ollama (défaut trop court : 2048)
# Jour 6 — vitesse. NUM_CTX réserve de la mémoire graphique (cache KV) même
# inutilisée : 5 extraits + consignes ≈ 2 000 tokens. Sur une carte de 8 Go,
# un contexte trop grand peut obliger Ollama à décharger un modèle entre deux
# questions. NUM_PREDICT plafonne la longueur de réponse (None = libre).
NUM_PREDICT = None
KEEP_ALIVE = "30m"       # garder les modèles en mémoire entre deux questions (défaut Ollama : 5 min)
# "vecteurs" (sens) ou "hybride" (sens + mots exacts, fusion RRF).
# Jour 4 : l'hybride retrouve les codes (Q17, Q18) et les tableaux, +11 points.
RECHERCHE = "hybride"
CANDIDATS_HYBRIDE = 20   # candidats pris dans chaque recherche avant fusion
PROMPT = "v1"            # "v2" testé au jour 4 : citations dégradées, pas gardé

# ── Fichiers produits ────────────────────────────────────────────────────
DOSSIER_DATA = RACINE / "data"
FICHIER_MORCEAUX = DOSSIER_DATA / "morceaux.jsonl"
DOSSIER_CHROMA = DOSSIER_DATA / "chroma"
