# Assistant RAG local — projet qualité des données CRM

Un assistant qui répond aux questions sur le projet [courtage-qualite-donnees](https://github.com/salgueirodrdpablo/courtage-qualite-donnees) en citant ses sources. Tout tourne en local avec Ollama : aucune donnée ne quitte la machine.

> En cours de construction : jour 2 sur 5.

## Plan

| Jour | Étape | État |
|---|---|---|
| 1 | Ollama, comparaison des modèles, ingestion et découpage | ✅ |
| 2 | Embeddings, base vectorielle, première réponse sourcée | ✅ |
| 3 | Jeu d'évaluation (30 questions) et mesures | |
| 4 | Recherche hybride, reranking, réglages du découpage | |
| 5 | Interface Streamlit, résultats avant / après | |

## Installation (Windows, PowerShell)

1. Installer [Ollama](https://ollama.com/download), puis :

   ```powershell
   ollama pull qwen2.5:7b      # moins de 16 Go de RAM : qwen2.5:3b
   ollama pull bge-m3          # embeddings, servira au jour 2
   ```

2. Cloner le portfolio **à côté** de ce dépôt :

   ```
   Documents\
     courtage-qualite-donnees\
     rag-courtage\
   ```

3. Environnement Python :

   ```powershell
   cd rag-courtage
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python -m pytest -q
   ```

## Jour 1

```powershell
python -m scripts.tester_modeles               # le « avant » : le modèle seul invente
python -m scripts.ingerer --exemples 3         # découpe les sources → data\morceaux.jsonl
python -m scripts.ingerer --taille 600         # comparer l'effet de la taille
```

**Découpage** (`rag/ingestion.py`) :

- Markdown coupé sur les titres ; chaque morceau commence par le chemin de ses titres (`[Règles > Q07 — Doublons]`), sinon « Comment on y est arrivé » ne veut rien dire seul.
- Python : docstrings et blocs de commentaires seulement, là où les règles sont expliquées.
- SQL : commentaires de chaque vue, avec le nom de la vue.
- Section trop longue : recoupée par paragraphes, avec chevauchement.
- Morceau trop court : fusionné avec le précédent.

## Jour 2

```powershell
python -m scripts.ingerer
python -m scripts.indexer                       # embeddings bge-m3 → data\chroma
python -m scripts.demander "Pourquoi un appel sans réponse ne compte pas comme contact ?" --passages
python -m scripts.demander                      # mode conversation
```

- **Recherche** (`rag/index.py`) : la question est transformée en vecteur, ChromaDB renvoie les 5 morceaux les plus proches (distance cosinus).
- **Génération** (`rag/reponse.py`) : le modèle reçoit les extraits numérotés et doit répondre uniquement avec eux, citer `[1]`, `[2]`…, et dire « Je ne trouve pas » sinon. Température 0, contexte de 8 192 tokens (celui d'Ollama par défaut est trop court et tronque les extraits en silence).

## Avant / après

| Question | Modèle seul (`qwen2.5:7b`) | Avec RAG |
|---|---|---|
| Un appel sans réponse compte-t-il comme contact ? | « peut effectivement être considéré comme un type de contact » — faux | bons extraits retrouvés, réponses à moitié juste (confond avec les clôtures en masse), sans citation |
| Qu'est-ce que la règle Q18 ? | ne sait pas, puis invente un « exemple hypothétique » | mauvais extraits (Q12, Q17), le modèle invente au lieu de refuser |
| hors sujet | | refus correct

## Structure

```
rag/            code réutilisable (config, ingestion…)
scripts/        points d'entrée, un par étape
tests/          pytest
sources/        exports Markdown supplémentaires (hors Git)
data/           fichiers produits (hors Git)
```
