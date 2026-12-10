"""Jour 3 — Évaluer le RAG avec des chiffres, pas à l'œil.

Deux étages, mesurés séparément (sinon on ne sait pas lequel corriger) :

RECHERCHE — les bons extraits sont-ils retrouvés ?
  touche@k  au moins un extrait vient d'une source attendue
  MRR       1 / rang du premier bon extrait (1 = en tête, 0,5 = 2e…) :
            récompense un bon extrait placé haut

  contexte    la réponse attendue est DANS les extraits (tous les mots-clés
              s'y trouvent). C'est la mesure qui tranche : contexte
              suffisant + réponse fausse = faute de la génération.

RÉPONSE — le modèle en fait-il bon usage ?
  justesse    tous les groupes de mots-clés attendus sont dans la réponse
              (un groupe = des variantes : ["e-mail", "email"] ;
              « re: » = expression régulière : "re:\\b5\\b")
  citée       la réponse cite au moins un extrait [n]
  bien citée  un extrait cité vient d'une source attendue
  refus       question hors sujet → « Je ne trouve pas… » ;
              question du projet → PAS de refus (sinon : refus à tort)

Les mots-clés sont une mesure grossière mais reproductible et gratuite.
Le juge (option) demande au modèle si la réponse est fidèle aux extraits :
plus fin, mais un modèle de 7 B qui se juge lui-même reste indulgent.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rag import config

PHRASE_REFUS = "je ne trouve pas"


def normaliser(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t.replace(" ", " ").replace(" ", " "))


def contient(texte_norm: str, variante: str) -> bool:
    if variante.startswith("re:"):
        return re.search(variante[3:], texte_norm) is not None
    return normaliser(variante) in texte_norm


@dataclass
class Question:
    id: str
    categorie: str
    question: str
    sources: list[str] = field(default_factory=list)
    mots_cles: list[list[str]] = field(default_factory=list)
    refus: bool = False
    note: str = ""


def charger(chemin: Path | None = None) -> list[Question]:
    chemin = chemin or config.RACINE / "eval" / "questions.json"
    return [Question(**q) for q in json.loads(chemin.read_text(encoding="utf-8"))]


@dataclass
class Resultat:
    id: str
    categorie: str
    question: str
    refus_attendu: bool
    rang_bon_extrait: int | None     # 1..k, None = absent
    touche: bool | None              # None pour une question hors sujet
    rr: float | None
    contexte: bool | None            # la réponse attendue est dans les extraits
    reponse: str
    a_refuse: bool
    mots_trouves: int
    mots_attendus: int
    juste: bool
    citee: bool
    bien_citee: bool | None
    juge: str | None = None
    secondes: float = 0.0
    sources_retrouvees: str = ""


def citations(reponse: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d{1,2})\]", reponse)}


def evaluer_une(q: Question, sources_retrouvees: list[str], reponse: str,
                secondes: float = 0.0, juge: str | None = None,
                textes: list[str] | None = None) -> Resultat:
    def attendue(src: str) -> bool:
        return any(s.lower() in src.lower() for s in q.sources)

    rang = next((i for i, s in enumerate(sources_retrouvees, start=1) if attendue(s)), None)
    norm = normaliser(re.sub(r"\[\d{1,2}\]", " ", reponse))   # « [1] » ne doit pas valider « 1 »
    a_refuse = PHRASE_REFUS in norm
    trouves = sum(any(contient(norm, v) for v in groupe) for groupe in q.mots_cles)
    contexte = None
    if textes is not None and not q.refus:
        ctx = normaliser(" ".join(textes))
        contexte = all(any(contient(ctx, v) for v in groupe) for groupe in q.mots_cles)
    cites = {n for n in citations(reponse) if 1 <= n <= len(sources_retrouvees)}

    if q.refus:
        juste = a_refuse
        bien_citee = None
    else:
        juste = not a_refuse and trouves == len(q.mots_cles)
        bien_citee = any(attendue(sources_retrouvees[n - 1]) for n in cites)

    return Resultat(
        id=q.id, categorie=q.categorie, question=q.question, refus_attendu=q.refus,
        rang_bon_extrait=rang,
        touche=None if q.refus else rang is not None,
        rr=None if q.refus else (1 / rang if rang else 0.0),
        contexte=contexte,
        reponse=reponse, a_refuse=a_refuse, mots_trouves=trouves,
        mots_attendus=len(q.mots_cles), juste=juste, citee=bool(cites),
        bien_citee=bien_citee, juge=juge, secondes=round(secondes, 1),
        sources_retrouvees=" | ".join(sources_retrouvees))


def _moyenne(valeurs) -> float | None:
    v = [float(x) for x in valeurs if x is not None]
    return round(sum(v) / len(v), 3) if v else None


def synthese(resultats: list[Resultat]) -> dict:
    projet = [r for r in resultats if not r.refus_attendu]
    hors = [r for r in resultats if r.refus_attendu]
    s = {
        "questions": len(resultats),
        "recherche_touche": _moyenne(r.touche for r in projet),
        "recherche_mrr": _moyenne(r.rr for r in projet),
        "recherche_contexte": _moyenne(r.contexte for r in projet),
        "faute_generation": _moyenne((r.contexte and not r.juste) for r in projet if r.contexte is not None),
        "reponse_juste": _moyenne(r.juste for r in projet),
        "reponse_citee": _moyenne(r.citee for r in projet),
        "reponse_bien_citee": _moyenne(r.bien_citee for r in projet),
        "refus_a_tort": _moyenne(r.a_refuse for r in projet),
        "refus_corrects": _moyenne(r.a_refuse for r in hors),
        "secondes_par_question": _moyenne(r.secondes for r in resultats),
    }
    if any(r.juge for r in resultats):
        s["juge_fidele"] = _moyenne((r.juge == "OUI") for r in resultats if r.juge)
    s["par_categorie"] = {
        c: {"n": len(g), "touche": _moyenne(r.touche for r in g), "juste": _moyenne(r.juste for r in g)}
        for c in dict.fromkeys(r.categorie for r in resultats)
        for g in [[r for r in resultats if r.categorie == c]]
    }
    return s


def ecrire(resultats: list[Resultat], s: dict, dossier: Path, nom: str) -> tuple[Path, Path]:
    import csv
    dossier.mkdir(parents=True, exist_ok=True)
    f_csv, f_json = dossier / f"{nom}.csv", dossier / f"{nom}.json"
    with f_csv.open("w", newline="", encoding="utf-8-sig") as f:      # -sig : Excel lit les accents
        w = csv.DictWriter(f, fieldnames=list(asdict(resultats[0]).keys()), delimiter=";")
        w.writeheader()
        for r in resultats:
            w.writerow(asdict(r))
    f_json.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    return f_csv, f_json


JUGE = """Voici des extraits de documentation, une question et une réponse.
La réponse est-elle entièrement appuyée par les extraits, sans rien ajouter qui n'y figure pas ?
Réponds par un seul mot : OUI ou NON.

{extraits}

Question : {question}
Réponse : {reponse}"""


def juger(question: str, extraits: str, reponse: str, modele: str | None = None) -> str:
    import ollama
    r = ollama.Client(host=config.OLLAMA_URL).chat(
        model=modele or config.MODELE_GENERATION,
        messages=[{"role": "user", "content": JUGE.format(extraits=extraits, question=question, reponse=reponse)}],
        options={"temperature": 0, "num_ctx": config.NUM_CTX})
    return "OUI" if "OUI" in r.message.content.upper()[:10] else "NON"
