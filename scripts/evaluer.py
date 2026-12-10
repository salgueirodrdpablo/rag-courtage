"""Jour 3 — Lance le jeu d'évaluation et écrit les scores.

    python -m scripts.evaluer --nom base                 # mesure de référence
    python -m scripts.evaluer --nom base --recherche     # recherche seule (rapide, sans génération)
    python -m scripts.evaluer --nom base --juge          # + juge de fidélité (2 fois plus long)
    python -m scripts.evaluer --nom k8 --k 8 --comparer base
    python -m scripts.evaluer --ids I01 R02              # quelques questions seulement

Jour 4 — un réglage à la fois, toujours comparé à la référence :
    python -m scripts.evaluer --nom hybride --hybride --comparer base_v2
    python -m scripts.evaluer --nom prompt_v2 --prompt v2 --comparer base_v2
    python -m scripts.evaluer --nom q14b --modele qwen2.5:14b --comparer base_v2
    (constantes : python -m scripts.ingerer --constantes, puis scripts.indexer)

Résultats : data/eval/<nom>.csv (une ligne par question, à ouvrir dans Excel)
            data/eval/<nom>.json (synthèse, sert aux comparaisons).
"""

import argparse
import json
import time

from rag import config, evaluation, index, reponse

LIBELLES = {
    "recherche_touche": "Recherche : bon extrait dans le top k",
    "recherche_mrr": "Recherche : MRR (rang du bon extrait)",
    "recherche_contexte": "Recherche : réponse dans les extraits",
    "faute_generation": "Réponse fausse malgré les bons extraits ↓",
    "reponse_juste": "Réponse juste (mots-clés)",
    "reponse_citee": "Réponse avec citation [n]",
    "reponse_bien_citee": "Citation d'une bonne source",
    "refus_a_tort": "Refus à tort (question du projet)   ↓",
    "refus_corrects": "Refus corrects (hors sujet)",
    "juge_fidele": "Juge : réponse fidèle aux extraits",
    "secondes_par_question": "Secondes par question               ↓",
}


def fmt(v, cle=""):
    if v is None:
        return "—"
    return f"{v:.1f} s" if cle.startswith("secondes") else f"{v:.0%}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", default=time.strftime("eval_%Y%m%d_%H%M"))
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--recherche", action="store_true", help="ne mesurer que la recherche")
    p.add_argument("--juge", action="store_true")
    p.add_argument("--comparer", help="nom d'une évaluation précédente")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--hybride", action="store_true", help="recherche hybride (défaut)")
    p.add_argument("--vecteurs", action="store_true", help="recherche par vecteurs seuls")
    p.add_argument("--prompt", choices=["v1", "v2"])
    p.add_argument("--modele", help="modèle de génération (ex. qwen2.5:14b)")
    p.add_argument("--num-ctx", type=int, help="fenêtre de contexte (jour 6)")
    p.add_argument("--num-predict", type=int, help="longueur max des réponses en tokens (jour 6)")
    a = p.parse_args()
    if a.num_ctx:
        config.NUM_CTX = a.num_ctx
    if a.num_predict:
        config.NUM_PREDICT = a.num_predict
    if a.hybride:
        config.RECHERCHE = "hybride"
    if a.vecteurs:
        config.RECHERCHE = "vecteurs"
    if a.prompt:
        config.PROMPT = a.prompt
    if a.modele:
        config.MODELE_GENERATION = a.modele

    questions = evaluation.charger()
    if a.ids:
        questions = [q for q in questions if q.id in a.ids]
    embed = index.embedder_ollama()
    resultats = []

    for n, q in enumerate(questions, start=1):
        t0 = time.perf_counter()
        passages = index.chercher(q.question, embed, k=a.k)
        texte = "" if a.recherche else "".join(reponse.repondre(q.question, passages, flux=False))
        duree = time.perf_counter() - t0
        juge = None
        if a.juge and not a.recherche and not q.refus:
            juge = evaluation.juger(q.question, reponse.construire_prompt(q.question, passages), texte)
        r = evaluation.evaluer_une(q, [p.source for p in passages], texte, duree, juge,
                                   textes=[p.texte for p in passages])
        resultats.append(r)

        rang = "hors sujet" if q.refus else (f"rang {r.rang_bon_extrait}" if r.rang_bon_extrait else "RATÉ")
        if not q.refus and not r.contexte:
            rang += " (incomplet)"
        etat = "" if a.recherche else ("✓" if r.juste else "✗")
        print(f"{n:2}/{len(questions)}  {q.id}  {rang:22} {etat}  {q.question[:55]}")

    s = evaluation.synthese(resultats)
    if a.recherche:
        s = {k: v for k, v in s.items() if k.startswith("recherche") or k in ("questions", "par_categorie")}
    s["reglages"] = {"k": a.k, "modele": config.MODELE_GENERATION, "embedding": config.MODELE_EMBEDDING,
                     "recherche": config.RECHERCHE, "prompt": config.PROMPT,
                     "num_ctx": config.NUM_CTX, "num_predict": config.NUM_PREDICT,
                     "morceaux_indexes": index.base().get_collection(index.COLLECTION).count()}
    dossier = config.DOSSIER_DATA / "eval"
    f_csv, _ = evaluation.ecrire(resultats, s, dossier, a.nom)

    ref = None
    if a.comparer:
        f_ref = dossier / f"{a.comparer}.json"
        ref = json.loads(f_ref.read_text(encoding="utf-8")) if f_ref.exists() else None
        if ref is None:
            print(f"(évaluation « {a.comparer} » introuvable)")

    print("\n" + "─" * 64)
    print(f"{'':42}{a.nom:>10}" + (f"{a.comparer:>12}" if ref else ""))
    for cle, lib in LIBELLES.items():
        if cle in s:
            print(f"{lib:42}{fmt(s[cle], cle):>10}" + (f"{fmt(ref.get(cle), cle):>12}" if ref else ""))
    print("\nPar catégorie (recherche · réponse juste) :")
    for c, v in s["par_categorie"].items():
        print(f"  {c:12} n={v['n']:2}   {fmt(v['touche']):>5} · {fmt(v['juste']):>5}")
    print(f"\nDétail : {f_csv}")


if __name__ == "__main__":
    main()
