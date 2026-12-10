# Assistant RAG local — documentation d'un projet data

Un assistant qui répond aux questions sur le projet [courtage-qualite-donnees](https://github.com/salgueirodrdpablo/courtage-qualite-donnees) (qualité des données d'un CRM de courtier en assurances) **en citant ses sources**, et qui refuse de répondre quand la documentation ne dit rien.

Tout tourne en local avec [Ollama](https://ollama.com) : **aucune donnée ne quitte la machine**.

**Résultat : de 75 % à 89 % de réponses justes** sur un jeu de 33 questions, sans changer de modèle, seulement en améliorant ce qu'on lui donne à lire. Chaque amélioration a été mesurée séparément, et celles qui n'aidaient pas ont été écartées.

## Avant / après

Sans RAG, le modèle invente :

| Question | `qwen2.5:7b` seul | Avec l'assistant |
|---|---|---|
| Un appel sans réponse compte-t-il comme contact ? | « peut effectivement être considéré comme un type de contact » — **faux** | non : les NR1…NR5 sont exclus, sauf s'ils sont suivis sous 2 jours d'un rendez-vous [2] |
| Qu'est-ce que la règle Q18 ? | « je n'ai pas d'informations », puis invente un « exemple hypothétique » | clients du périmètre sans aucune échéance ouverte, hors « Ne pas contacter » [1] |
| Quelle est la capitale du Pérou ? | Lima | « Je ne trouve pas cette information dans la documentation du projet. » |

## Comment ça marche

```mermaid
flowchart LR
    S[Docs, code Python, SQL<br/>du portfolio] -->|découpage| M[≈ 400 morceaux]
    M -->|bge-m3| V[(ChromaDB<br/>vecteurs)]
    M --> B[(BM25<br/>mots exacts)]
    Q[Question] --> V & B
    V & B -->|fusion RRF| E[5 extraits]
    E --> L[qwen2.5:7b<br/>répond en citant 1, 2…<br/>ou refuse]
```

1. **Ingestion** (`rag/ingestion.py`) : Markdown découpé selon ses titres, chaque morceau gardant le chemin de ses titres (« Règles > Q07 — Doublons ») ; pour le Python, docstrings, commentaires et **constantes** (`REGLES`, `SEUIL_MINUTE = 20`) ; pour le SQL, les commentaires de chaque vue.
2. **Recherche hybride** (`rag/index.py`) : embeddings `bge-m3` pour le sens, BM25 pour les mots exacts (codes Q18, noms de constantes), classements fusionnés par Reciprocal Rank Fusion.
3. **Génération** (`rag/reponse.py`) : le modèle ne reçoit que les extraits numérotés, doit citer `[n]` après chaque affirmation et dire « Je ne trouve pas » sinon. Température 0.

## Évaluation

33 questions (`eval/questions.json`) : règles métier, identifiants de règles, procédures, pièges techniques, chiffres, et 5 questions hors sujet qui doivent être refusées. Un test vérifie que les réponses attendues figurent bien dans les sources : le jeu d'évaluation est lui-même contrôlé.

La recherche et la génération sont **mesurées séparément**, pour savoir quoi corriger :

| Mesure | Question posée |
|---|---|
| Réponse dans les extraits | la recherche a-t-elle fourni ce qu'il fallait ? |
| Fausse malgré les bons extraits | le modèle a-t-il mal lu ? |
| Réponse juste | tous les éléments attendus sont-ils dans la réponse ? |
| Bonne source citée | la citation `[n]` renvoie-t-elle à une source attendue ? |
| Refus corrects / à tort | refuse-t-il ce qu'il ne sait pas, et seulement ça ? |

### Résultats

| Version | Réponse dans les extraits | **Réponse juste** | Bonne source citée | Refus corrects | Refus à tort |
|---|---|---|---|---|---|
| Référence (vecteurs seuls) | 89 % | 75 % | 79 % | 100 % | 4 % |
| + prompt plus directif | 89 % | 75 % | 64 % | 100 % | 7 % |
| + constantes indexées | 96 % | 82 % | 82 % | 100 % | 4 % |
| + recherche hybride | 96 % | 86 % | 82 % | 100 % | 0 % |
| **Retenu : hybride + constantes** | **96 %** | **89 %** | **86 %** | **100 %** | **4 %** |
| Même configuration, `qwen2.5:14b` | 96 % | 93 % | 93 % | **80 %** | 4 % |

*33 questions : une question vaut environ 3 points.*

### Ce que j'en retiens

- **Lire les échecs avant de corriger.** Les 10 échecs de départ avaient quatre causes différentes : une mesure fausse, une ingestion incomplète, une recherche ratée, une génération ratée. Chacune appelait une correction différente.
- **Corriger la mesure d'abord.** Une réponse juste formulée autrement (« étapes 1, 2 et 5 ») était comptée fausse, et la citation « [1] » validait par erreur le chiffre « 1 ». Une mesure fausse fausse toutes les comparaisons qui suivent.
- **La recherche hybride est le meilleur gain.** Les embeddings captent le sens mais confondent Q17 et Q18 ; les mots exacts les distinguent.
- **Un bug de découpage cassait la recherche.** Les tableaux des docstrings étaient éclatés ligne par ligne ; une fois la mise en page gardée, Q18 est passée de « ratée » au rang 1.
- **Le prompt plus directif n'a pas été gardé.** Il réglait une question, en cassait une autre et dégradait les citations : un modèle de 7B s'embrouille dans des consignes plus longues.
- **Le modèle plus gros n'a pas été gardé.** Le 14B gagne une question mais a répondu à « Qui a gagné la Coupe du monde 2022 ? » avec ses propres connaissances. Pour un assistant documentaire, c'est le pire défaut : on ne sait plus si la réponse vient de la doc. Et il est 2 fois plus lent.

### Limites connues

- **Appels sans réponse** : la documentation donne la règle mais pas sa raison, et l'exception (« sauf si suivi sous 2 jours ») est dans une autre cellule du tableau. Le modèle la contredit parfois. La correction passerait par la documentation, pas par le modèle : l'évaluation sert aussi d'audit de la doc.
- **Réponses partielles** : à une question large (« toutes les conditions pour être Actif »), le modèle répond avec ce qu'il trouve puis ajoute « Je ne trouve pas cette information ». L'interface le signale comme réponse partielle plutôt que de retoucher le prompt.
- **Convention de nommage** : le tableau de la charte est retrouvé, mais trop bas (rang 4) et incomplet.
- 33 questions écrites par l'auteur du projet : c'est assez pour comparer des réglages, pas pour garantir un taux d'erreur en production.

## Vitesse

`scripts/mesurer_vitesse.py` découpe le temps de chaque réponse : embedding, recherche, chargement du modèle, délai avant le premier mot, écriture.

| | Avant | Après |
|---|---|---|
| Recherche (embedding + vecteurs + BM25) | 2,2 s | **0,1 s** |
| Délai avant le premier mot | 4,8 s | **0,3 s** |
| Réponse complète, mode Standard (≈ 9 tokens/s) | ≈ 12 s | **≈ 7,5 s** |
| Réponse complète, mode Performances (≈ 34 tokens/s) | — | *à mesurer* |

- **Mesurer avant d'optimiser.** Mon hypothèse de départ (modèles déchargés entre deux questions, contexte trop grand) était fausse : les deux modèles restaient bien en mémoire graphique. Réduire le contexte n'a rien changé et n'a pas été gardé.
- **Le vrai coupable : `localhost` sous Windows.** Chaque nouvelle connexion essaie d'abord IPv6, sur laquelle Ollama n'écoute pas, et perd 2 s avant de passer en IPv4. Passer à `127.0.0.1` a retiré 4 s par question (embedding et génération).
- **Le reste dépend du portable, pas du code.** La vitesse d'écriture du même modèle a varié de 2 à 34 tokens/s selon le mode d'alimentation, le profil du ventilateur et la chauffe.

## Installation (Windows, PowerShell)

1. Installer [Ollama](https://ollama.com/download), puis :

   ```powershell
   ollama pull qwen2.5:7b      # moins de 16 Go de RAM : qwen2.5:3b
   ollama pull bge-m3
   ```

2. Cloner le portfolio **à côté** de ce dépôt (ou indiquer son chemin dans `rag/config.py`, `SOURCES`) :

   ```
   Documents\
     courtage-qualite-donnees\
     rag-courtage\
   ```

3. Environnement Python et index :

   ```powershell
   cd rag-courtage
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python -m pytest -q
   python -m scripts.ingerer
   python -m scripts.indexer
   ```

## Utilisation

```powershell
streamlit run app.py                                   # interface web
python -m scripts.demander "Qu'est-ce que la règle Q18 ?" --passages
python -m scripts.evaluer --nom essai                  # évaluation complète
python -m scripts.evaluer --nom essai --vecteurs --comparer final   # comparer un réglage
python -m scripts.tester_modeles                       # modèles seuls, sans RAG
python -m scripts.mesurer_vitesse --nom essai          # où passe le temps
```

## Structure

```
app.py          interface Streamlit
rag/            config, ingestion, index (vecteurs + BM25), réponse, évaluation
scripts/        ingerer, indexer, demander, evaluer, tester_modeles, mesurer_vitesse
eval/           jeu de 33 questions
tests/          pytest (28 tests, sans Ollama)
sources/        exports Markdown supplémentaires (hors Git)
data/           index et résultats d'évaluation (hors Git)
```

## Stack

Python · Ollama (`qwen2.5:7b`, `bge-m3`) · ChromaDB · rank-bm25 · Streamlit · pytest
