"""Jour 6 — Où passe le temps d'une réponse ?

    python -m scripts.mesurer_vitesse --nom actuel
    python -m scripts.mesurer_vitesse --nom actuel_froid --froid       # modèles déchargés avant
    python -m scripts.mesurer_vitesse --nom ctx4k --num-ctx 4096 --comparer actuel
    python -m scripts.mesurer_vitesse --nom court --num-predict 300 --comparer actuel
    python -m scripts.mesurer_vitesse --nom q3b --modele qwen2.5:3b --comparer actuel

8 questions représentatives du jeu d'évaluation, posées l'une après l'autre.
Pour chacune, le temps est découpé en :

  embedding    transformer la question en vecteur (bge-m3)
  recherche    vecteurs + BM25 + fusion (embedding compris)
  chargement   charger le modèle de génération en mémoire (0 s s'il y était déjà)
  1er mot      délai avant le premier mot affiché : ce que l'utilisateur ressent
  écriture     génération de la réponse ; dépend du nombre de tokens et des tokens/s

Puis l'état de la mémoire graphique (ollama ps) : un modèle qui n'est pas à
100 % sur la carte graphique tourne en partie sur le processeur, donc lentement.

Aucune mesure de justesse ici : un réglage plus rapide doit ensuite repasser
python -m scripts.evaluer pour vérifier qu'il ne dégrade pas les réponses.
"""

import argparse
import json
import statistics
import time

import ollama

from rag import config, evaluation, index, reponse

QUESTIONS = ["R01", "R04", "R08", "I01", "P01", "T01", "C02", "H01"]


def decharger(client):
    """Retire les deux modèles de la mémoire, pour mesurer un démarrage à froid."""
    for m in (config.MODELE_GENERATION, config.MODELE_EMBEDDING):
        try:
            if m == config.MODELE_EMBEDDING:
                client.embed(model=m, input="x", keep_alive=0)
            else:
                client.generate(model=m, prompt="", keep_alive=0)
        except Exception:
            pass
    time.sleep(2)


def etat_memoire(client) -> list[str]:
    lignes = []
    for m in client.ps().models:
        gpu = (m.size_vram or 0) / m.size if m.size else 0
        ou = "100 % carte graphique" if gpu > 0.99 else f"{gpu:.0%} carte graphique / {1 - gpu:.0%} processeur"
        lignes.append(f"  {m.model:22} {m.size / 1e9:5.1f} Go   {ou}")
    return lignes or ["  (aucun modèle chargé)"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", default=time.strftime("vitesse_%H%M"))
    p.add_argument("--comparer")
    p.add_argument("--modele")
    p.add_argument("--num-ctx", type=int)
    p.add_argument("--num-predict", type=int)
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--froid", action="store_true", help="décharger les modèles avant de commencer")
    a = p.parse_args()
    if a.modele:
        config.MODELE_GENERATION = a.modele
    if a.num_ctx:
        config.NUM_CTX = a.num_ctx
    if a.num_predict:
        config.NUM_PREDICT = a.num_predict

    client = ollama.Client(host=config.OLLAMA_URL)
    if a.froid:
        print("Déchargement des modèles…")
        decharger(client)

    questions = {q.id: q for q in evaluation.charger()}
    embed_brut = index.embedder_ollama()
    duree_embed = []

    def embed(textes):
        t = time.perf_counter()
        v = embed_brut(textes)
        duree_embed.append(time.perf_counter() - t)
        return v

    print(f"\n{config.MODELE_GENERATION} · num_ctx {config.NUM_CTX} · "
          f"num_predict {config.NUM_PREDICT or 'libre'} · k {a.k} · recherche {config.RECHERCHE}\n")
    print(f"{'':5}{'embed.':>8}{'recher.':>8}{'charg.':>8}{'1er mot':>9}{'écrit.':>8}"
          f"{'tok in':>8}{'tok out':>8}{'tok/s':>7}{'TOTAL':>8}")
    lignes = []
    for qid in QUESTIONS:
        q = questions[qid]
        t0 = time.perf_counter()
        passages = index.chercher(q.question, embed, k=a.k)
        t_recherche = time.perf_counter() - t0
        _, s = reponse.repondre_mesure(q.question, passages)
        ligne = {"id": qid, "embedding": duree_embed[-1], "recherche": t_recherche, **s,
                 "total": t_recherche + s["total"]}
        lignes.append(ligne)
        print(f"{qid:5}{ligne['embedding']:7.1f}s{ligne['recherche']:7.1f}s{s['chargement']:7.1f}s"
              f"{s['premier_mot'] + t_recherche:8.1f}s{s['ecriture']:7.1f}s"
              f"{s['tokens_entree']:8}{s['tokens_sortie']:8}{s['tokens_par_s']:7.0f}{ligne['total']:7.1f}s")

    med = lambda cle: statistics.median(l[cle] for l in lignes)
    synthese = {
        "reglages": {"modele": config.MODELE_GENERATION, "num_ctx": config.NUM_CTX,
                     "num_predict": config.NUM_PREDICT, "k": a.k, "froid": a.froid},
        "total_median": med("total"),
        "total_max": max(l["total"] for l in lignes),
        "premier_mot_median": statistics.median(l["premier_mot"] + l["recherche"] for l in lignes),
        "recherche_median": med("recherche"),
        "rechargements": sum(l["chargement"] > 0.5 for l in lignes),
        "chargement_total": sum(l["chargement"] for l in lignes),
        "tokens_par_s_median": med("tokens_par_s"),
        "tokens_sortie_median": med("tokens_sortie"),
    }

    print("\nMémoire après la série (ollama ps) :")
    print("\n".join(etat_memoire(client)))

    dossier = config.DOSSIER_DATA / "vitesse"
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / f"{a.nom}.json").write_text(
        json.dumps({"synthese": synthese, "questions": lignes}, ensure_ascii=False, indent=2), encoding="utf-8")

    ref = None
    if a.comparer:
        f = dossier / f"{a.comparer}.json"
        ref = json.loads(f.read_text(encoding="utf-8"))["synthese"] if f.exists() else None
    libelles = [("total_median", "Temps total, médiane", "s"), ("total_max", "Temps total, pire cas", "s"),
                ("premier_mot_median", "Délai avant le 1er mot, médiane", "s"),
                ("recherche_median", "Recherche, médiane", "s"),
                ("rechargements", "Questions avec rechargement du modèle", ""),
                ("chargement_total", "Temps perdu en chargements", "s"),
                ("tokens_par_s_median", "Vitesse d'écriture (tokens/s)", ""),
                ("tokens_sortie_median", "Longueur des réponses (tokens)", "")]
    print("\n" + "─" * 64)
    print(f"{'':42}{a.nom:>10}" + (f"{a.comparer:>12}" if ref else ""))
    for cle, lib, u in libelles:
        v = f"{synthese[cle]:.1f}{u}" if u else f"{synthese[cle]:.0f}"
        r = (f"{ref[cle]:.1f}{u}" if u else f"{ref[cle]:.0f}") if ref else ""
        print(f"{lib:42}{v:>10}" + (f"{r:>12}" if ref else ""))


if __name__ == "__main__":
    main()
