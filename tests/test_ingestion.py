from rag import config, ingestion
from rag.ingestion import decouper_markdown, decouper_python, decouper_sql, recouper


def test_titres_markdown_gardent_leur_chemin():
    md = "# Règles\nintro du doc assez longue pour rester seule.\n\n## Q07 — Doublons\nDeux comptes...\n### Historique\n15.10 : comptes liés exclus."
    m = decouper_markdown(md, "x.md")
    assert [x.titre for x in m] == ["Règles", "Règles > Q07 — Doublons",
                                    "Règles > Q07 — Doublons > Historique"]
    assert m[-1].texte.startswith("[Règles > Q07 — Doublons > Historique]")


def test_pas_de_titre_dans_un_bloc_de_code():
    md = "# Doc\n```bash\n# ceci est un commentaire shell\n```\nfin"
    assert len(decouper_markdown(md, "x.md")) == 1


def test_recouper_respecte_la_taille_et_chevauche():
    texte = "\n\n".join(f"Paragraphe {i} " + "mot " * 60 for i in range(10))
    bouts = recouper(texte, taille=500, chevauchement=100)
    assert len(bouts) > 1
    assert all(len(b) <= 500 for b in bouts)
    # le début du 2e morceau reprend la fin du 1er
    assert bouts[1][:30].strip() in bouts[0]


def test_recouper_texte_court_inchange():
    assert recouper("court", taille=100) == ["court"]
    assert recouper("   ", taille=100) == []


def test_python_docstrings_et_commentaires():
    src = '"""Module qui fait une chose importante pour les règles du projet de qualité."""\n' \
          "# Clôtures en masse : une tâche fermée en masse n est pas un contact client.\n# Seuil : 20 tâches ou plus fermées dans la même minute.\nX = 1\n" \
          "def f():\n    '''" + "Explication détaillée de la fonction. " * 3 + "'''\n"
    titres = [m.titre for m in decouper_python(src, "a/mod.py")]
    assert "mod.py" in titres
    assert "mod.py > f" in titres
    assert any("commentaire" in t for t in titres)


def test_sql_commentaires_avec_nom_de_vue():
    sql = ("-- Q18 : clients sans échéance ouverte, hors Ne_pas_contacter, marqueurs 2090+\n"
           "-- exclus parce que ce sont des repères volontaires.\n"
           "CREATE VIEW v_q18 AS SELECT 1;")
    m = decouper_sql(sql, "s.sql")
    assert m and m[0].titre == "s.sql > v_q18"


def test_ingestion_complete_dedoublonne(tmp_path):
    (tmp_path / "a.md").write_text("# T\n" + "contenu identique " * 10, encoding="utf-8")
    (tmp_path / "sous").mkdir()
    (tmp_path / "sous" / "b.md").write_text("# T\n" + "autre contenu " * 10, encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "c.md").write_text("# ignoré\n" + "x " * 100, encoding="utf-8")
    morceaux = ingestion.ingerer([tmp_path])
    assert {m.source for m in morceaux} == {f"{tmp_path.name}/a.md", f"{tmp_path.name}/sous/b.md"}
    chemin = ingestion.ecrire(morceaux, tmp_path / "m.jsonl")
    assert [m.id for m in ingestion.lire(chemin)] == [m.id for m in morceaux]


def test_recoupage_garde_la_mise_en_page_des_lignes():
    tableau = "\n".join(f"{i} Classe{i}        règle numéro {i} assez longue pour remplir" for i in range(40))
    bouts = recouper(tableau, taille=600, chevauchement=100)
    assert len(bouts) > 1
    assert all("\n\n" not in b for b in bouts)       # pas de lignes vides insérées
    assert bouts[1].split("\n")[0].startswith(tuple("0123456789"))  # reprise en début de ligne


def test_constantes_python(monkeypatch):
    monkeypatch.setattr(config, "INDEXER_CONSTANTES", True)
    src = ('SEUIL_MINUTE = 20\nRACINE = Path(__file__).parent\nx = 3\n'
           'REGLES = [\n    dict(id="Q18", libelle="Clients sans échéance"),\n'
           '    dict(id="Q17", libelle="Statut désactivé"),\n]\n')
    m = {x.titre: x.texte for x in decouper_python(src, "a/qc.py")}
    assert "qc.py > REGLES Q18" in m and "Clients sans échéance" in m["qc.py > REGLES Q18"]
    assert "SEUIL_MINUTE = 20" in m["qc.py > constantes"]
    assert "RACINE" not in m["qc.py > constantes"] and "x = 3" not in m["qc.py > constantes"]


def test_constantes_desactivables(monkeypatch):
    monkeypatch.setattr(config, "INDEXER_CONSTANTES", False)
    assert not any("constantes" in x.titre for x in decouper_python("SEUIL = 20\n", "a/qc.py"))
