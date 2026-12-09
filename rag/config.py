"""Réglages du projet. Tout ce qui se change souvent est ici, nulle part ailleurs."""

from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent

# ── Sources ──────────────────────────────────────────────────────────────
# Dossiers à indexer. Par défaut : le portfolio cloné à côté de ce dépôt.
#   Documents/
#     courtage-qualite-donnees/   ← git clone du portfolio
#     rag-courtage/               ← ce dépôt
# Ajoutez d'autres dossiers ici (ex. RACINE / "sources" pour des exports Markdown).
SOURCES = [
    RACINE.parent / "stage_data_portfolio" / "courtage-qualite-donnees",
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

# ── Modèles (Ollama) ─────────────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434"
MODELE_EMBEDDING = "bge-m3"
MODELE_GENERATION = "qwen2.5:7b"     # moins de 16 Go de RAM : "qwen2.5:3b"
MODELES_A_COMPARER = ["qwen2.5:7b", "mistral:7b", "llama3.2:3b"]

# ── Fichiers produits ────────────────────────────────────────────────────
DOSSIER_DATA = RACINE / "data"
FICHIER_MORCEAUX = DOSSIER_DATA / "morceaux.jsonl"
