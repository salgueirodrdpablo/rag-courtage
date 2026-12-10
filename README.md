# Assistant RAG local — projet qualité des données CRM

Un assistant qui répond aux questions sur le projet [courtage-qualite-donnees](https://github.com/salgueirodrdpablo/courtage-qualite-donnees) en citant ses sources. Tout tourne en local avec Ollama : aucune donnée ne quitte la machine.

> En cours de construction : jour 4 sur 5.

## Plan

| Jour | Étape | État |
|---|---|---|
| 1 | Ollama, comparaison des modèles, ingestion et découpage | ✅ |
| 2 | Embeddings, base vectorielle, première réponse sourcée | ✅ |
| 3 | Jeu d'évaluation (33 questions) et mesures | ✅ |
| 4 | Recherche hybride, prompt v2, constantes indexées, mesures corrigées | ✅ |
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

## Jour 3 — évaluation

```powershell
python -m scripts.evaluer --nom base --recherche     # recherche seule, environ 1 min
python -m scripts.evaluer --nom base                 # complet, environ 5 min
python -m scripts.evaluer --nom base_juge --juge     # + juge de fidélité
```

33 questions (`eval/questions.json`) : règles métier, identifiants de règles (Q02, Q18…), procédures, pièges techniques, chiffres, et 5 questions hors sujet qui doivent être refusées. Pour chacune : les sources attendues et les mots-clés que doit contenir une bonne réponse. Un test vérifie que ces mots-clés figurent bien dans les sources attendues : le jeu d'évaluation est lui-même contrôlé.

| Mesure | Ce qu'elle dit |
|---|---|
| Bon extrait dans le top k | la recherche a-t-elle trouvé au moins un passage d'une source attendue ? |
| MRR | à quel rang (1 = en tête) ? |
| Réponse juste | tous les mots-clés attendus sont dans la réponse |
| Citation / bonne source | la réponse cite `[n]`, et `[n]` vient d'une source attendue |
| Refus à tort / corrects | refuse-t-il ce qu'il sait, accepte-t-il ce qu'il ne sait pas ? |
| Juge (option) | le modèle juge si la réponse n'ajoute rien aux extraits |

## Jour 4 — améliorer, une mesure à la fois

Lecture des 10 échecs de `base` (`data\eval\base.csv`), classés par cause :

| Cause | Questions | Correction | Réglage |
|---|---|---|---|
| Mesure fausse | P03 (réponse juste en numéros), R06 (question ambiguë) | questions corrigées, mots-clés en expression régulière, citations `[n]` retirées avant comparaison | — (nouvelle référence `base_v2`) |
| Ingestion | I01, I02 : définitions dans `REGLES`, pas dans les commentaires | indexer les constantes Python | `ingerer --constantes` |
| Recherche | P04 : tableau jamais retrouvé | vecteurs + BM25, fusion RRF | `--hybride` |
| Génération | R02, R03, R04, P02 | prompt v2 : exceptions, valeurs des constantes, une seule règle | `--prompt v2` |

Nouvelles mesures : **réponse dans les extraits** (tous les mots-clés attendus sont dans le contexte envoyé) et **réponse fausse malgré les bons extraits** (faute de la génération seule).

```powershell
python -m scripts.evaluer --nom base_v2                                  # nouvelle référence
python -m scripts.evaluer --nom prompt_v2 --prompt v2 --comparer base_v2
python -m scripts.evaluer --nom hybride --hybride --comparer base_v2
python -m scripts.ingerer --constantes; python -m scripts.indexer
python -m scripts.evaluer --nom constantes --comparer base_v2
python -m scripts.evaluer --nom tout --hybride --prompt v2 --comparer base_v2
python -m scripts.evaluer --nom tout_14b --hybride --prompt v2 --modele qwen2.5:14b --comparer tout
```

## Avant / après

| Question | Modèle seul (`qwen2.5:7b`) | Avec RAG |
|---|---|---|
| Un appel sans réponse compte-t-il comme contact ? | « peut effectivement être considéré comme un type de contact » — faux | |
| Qu'est-ce que la règle Q18 ? | ne sait pas, puis invente un « exemple hypothétique » | |

## Structure

```
rag/            code réutilisable (config, ingestion…)
scripts/        points d'entrée, un par étape
tests/          pytest
sources/        exports Markdown supplémentaires (hors Git)
data/           fichiers produits (hors Git)
```
