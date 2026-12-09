import pytest

from rag import config, evaluation
from rag.evaluation import Question, evaluer_une, normaliser, synthese

Q = Question("X", "règle", "Q ?", sources=["regles_metier.md"], mots_cles=[["e-mail", "email"], ["rendez-vous"]])
H = Question("H", "hors sujet", "Capitale ?", refus=True)
SRC = ["p/README.md", "p/docs/regles_metier.md", "p/x.py"]


def test_normaliser_retire_accents_et_casse():
    assert normaliser("Échéance  Réglée") == "echeance reglee"


def test_reponse_juste_et_bien_citee():
    r = evaluer_une(Q, SRC, "Un Email ou un rendez-vous passé [2].")
    assert r.rang_bon_extrait == 2 and r.rr == 0.5 and r.touche
    assert r.juste and r.citee and r.bien_citee and not r.a_refuse


def test_mot_cle_manquant_et_mauvaise_citation():
    r = evaluer_une(Q, SRC, "Un e-mail [1].")
    assert r.mots_trouves == 1 and not r.juste
    assert r.citee and not r.bien_citee


def test_citation_hors_plage_ignoree():
    assert not evaluer_une(Q, SRC, "e-mail, rendez-vous [9]").citee


def test_refus():
    assert evaluer_une(H, SRC, "Je ne trouve pas cette information.").juste
    assert not evaluer_une(H, SRC, "Lima.").juste
    r = evaluer_une(Q, SRC, "Je ne trouve pas cette information dans la documentation du projet.")
    assert r.a_refuse and not r.juste


def test_recherche_ratee():
    r = evaluer_une(Q, ["a.md", "b.md"], "")
    assert r.touche is False and r.rr == 0.0


def test_synthese():
    s = synthese([evaluer_une(Q, SRC, "e-mail rendez-vous [2]"),
                  evaluer_une(Q, ["a.md"], "Je ne trouve pas"),
                  evaluer_une(H, SRC, "Je ne trouve pas")])
    assert s["recherche_touche"] == 0.5 and s["reponse_juste"] == 0.5
    assert s["refus_a_tort"] == 0.5 and s["refus_corrects"] == 1.0
    assert s["par_categorie"]["règle"]["n"] == 2


def test_jeu_de_questions_bien_forme():
    qs = evaluation.charger()
    assert len({q.id for q in qs}) == len(qs) >= 30
    for q in qs:
        assert q.refus or (q.sources and q.mots_cles), q.id


def test_reponses_attendues_presentes_dans_les_sources():
    """Garde-fou du jeu d'évaluation lui-même : chaque groupe de mots-clés
    doit figurer dans au moins une source attendue. Sinon, c'est la
    question qui est fausse, pas le RAG."""
    racine = config.SOURCES[0]
    if not racine.exists():
        pytest.skip("portfolio absent")
    fichiers = {f.name: normaliser(f.read_text(encoding="utf-8", errors="replace"))
                for f in racine.rglob("*") if f.suffix in config.EXTENSIONS and ".git" not in f.parts}
    for q in evaluation.charger():
        if q.refus:
            continue
        textes = [t for nom, t in fichiers.items() if nom in q.sources]
        assert textes, f"{q.id} : aucune source attendue trouvée"
        for groupe in q.mots_cles:
            assert any(normaliser(v) in t for t in textes for v in groupe), f"{q.id} : {groupe}"
