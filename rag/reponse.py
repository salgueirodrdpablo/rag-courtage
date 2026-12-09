"""Jour 2 — Génération : la question + les passages retrouvés → une réponse sourcée.

Le modèle ne « sait » rien du projet : tout ce qu'il peut dire doit venir
des extraits. Le prompt lui impose trois choses :
  1. répondre uniquement à partir des extraits ;
  2. citer chaque affirmation par son numéro d'extrait [1], [2]… ;
  3. dire « je ne trouve pas » plutôt qu'inventer.
"""

from __future__ import annotations

from typing import Iterator

from rag import config
from rag.index import Resultat

SYSTEME = """Tu es l'assistant documentaire d'un projet de qualité des données CRM \
chez un courtier en assurances suisse.

Règles :
- Réponds UNIQUEMENT à partir des extraits fournis. N'utilise aucune connaissance extérieure.
- Après chaque affirmation, cite l'extrait utilisé entre crochets : [1], [2]…
- Si les extraits ne permettent pas de répondre, dis exactement : \
« Je ne trouve pas cette information dans la documentation du projet. » et rien d'autre.
- Réponds en français, de façon concise (5 phrases au plus), sans introduction."""


def construire_prompt(question: str, passages: list[Resultat]) -> str:
    extraits = "\n\n".join(f"[{i}] (source : {p.source})\n{p.texte}"
                           for i, p in enumerate(passages, start=1))
    return f"Extraits :\n\n{extraits}\n\nQuestion : {question}"


def repondre(question: str, passages: list[Resultat], modele: str | None = None,
             flux: bool = True) -> Iterator[str]:
    """Renvoie la réponse morceau par morceau (affichage au fil de l'eau)."""
    import ollama
    client = ollama.Client(host=config.OLLAMA_URL)
    messages = [{"role": "system", "content": SYSTEME},
                {"role": "user", "content": construire_prompt(question, passages)}]
    options = {"temperature": 0, "num_ctx": config.NUM_CTX}
    if flux:
        for part in client.chat(model=modele or config.MODELE_GENERATION,
                                messages=messages, options=options, stream=True):
            yield part.message.content
    else:
        yield client.chat(model=modele or config.MODELE_GENERATION,
                          messages=messages, options=options).message.content
