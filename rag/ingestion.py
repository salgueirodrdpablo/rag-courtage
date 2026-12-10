"""Lecture des sources et découpage en morceaux (« chunks »).

Pourquoi découper : un modèle d'embedding résume un texte en UN vecteur.
Un document entier donne un vecteur flou ; un passage de quelques
paragraphes donne un vecteur précis, que la recherche retrouve bien.

Stratégie, du plus naturel au plus brutal :
  1. Markdown : on coupe sur les titres (#, ##, ###). Chaque section garde
     le chemin de ses titres (« Règles > Q07 — Doublons »), ajouté en tête
     du morceau : sans lui, « Comment on y est arrivé » ne veut rien dire.
  2. Python : on garde les docstrings (module, fonctions) et les blocs de
     commentaires, pas le code — c'est là que les règles sont expliquées.
  3. SQL : on garde les blocs de commentaires (-- …) avec la vue qui suit.
  4. Une section trop longue est recoupée par paragraphes, avec un
     chevauchement pour ne pas couper une idée en deux.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rag import config


@dataclass
class Morceau:
    texte: str
    source: str              # chemin relatif du fichier
    titre: str               # chemin des titres, ou nom de fonction / vue
    type: str                # markdown | python | sql
    id: str = field(default="")

    def __post_init__(self):
        if not self.id:
            cle = f"{self.source}|{self.titre}|{self.texte}"
            self.id = hashlib.sha1(cle.encode("utf-8")).hexdigest()[:16]


# ── Parcours des fichiers ────────────────────────────────────────────────
def lister_fichiers(sources=None) -> list[tuple[Path, Path]]:
    """(racine, fichier) pour chaque fichier à indexer, trié."""
    trouves = []
    for racine in sources or config.SOURCES:
        racine = Path(racine)
        if not racine.exists():
            continue
        for f in racine.rglob("*"):
            if (f.is_file() and f.suffix in config.EXTENSIONS
                    and not set(f.relative_to(racine).parts) & config.DOSSIERS_IGNORES):
                trouves.append((racine, f))
    return sorted(trouves, key=lambda rf: str(rf[1]))


# ── Découpage générique ──────────────────────────────────────────────────
def recouper(texte: str, taille: int | None = None, chevauchement: int | None = None) -> list[str]:
    """Coupe un texte trop long par paragraphes, puis par phrases si un
    paragraphe dépasse à lui seul la taille. Chevauchement : la fin du
    morceau précédent est répétée au début du suivant."""
    taille = taille or config.TAILLE_MORCEAU
    chevauchement = config.CHEVAUCHEMENT if chevauchement is None else chevauchement
    texte = texte.strip()
    if len(texte) <= taille:
        return [texte] if texte else []

    # Unités = (texte, séparateur qui la précède). Un paragraphe trop long
    # est coupé en LIGNES (séparateur \n, la mise en page est gardée :
    # tableaux alignés, listes), puis une ligne trop longue en phrases.
    unites: list[tuple[str, str]] = []
    for para in re.split(r"\n\s*\n", texte):
        if len(para) <= taille:
            unites.append((para, "\n\n"))
            continue
        for i, ligne in enumerate(para.splitlines()):
            sep = "\n\n" if i == 0 else "\n"
            if len(ligne) <= taille:
                unites.append((ligne, sep))
            else:
                for j, phrase in enumerate(re.split(r"(?<=[.!?;])\s+", ligne)):
                    unites.append((phrase, sep if j == 0 else " "))

    morceaux, courant = [], ""
    for u, sep in unites:
        u = u.rstrip()
        if not u.strip():
            continue
        if courant and len(courant) + len(u) + len(sep) > taille:
            morceaux.append(courant)
            reprise = courant[-chevauchement:] if chevauchement else ""
            # reprendre à un début de ligne si possible, sinon de mot
            if "\n" in reprise:
                reprise = reprise[reprise.find("\n") + 1:]
            elif " " in reprise:
                reprise = reprise[reprise.find(" ") + 1:]
            courant = (reprise + sep + u) if reprise else u
        else:
            courant = (courant + sep + u) if courant else u
        while len(courant) > taille:           # unité géante sans ponctuation
            morceaux.append(courant[:taille])
            courant = courant[taille - chevauchement:]
    if courant:
        morceaux.append(courant)
    return morceaux


def fusionner_petits(morceaux: list[Morceau]) -> list[Morceau]:
    """Un morceau très court (titre seul, une ligne) est rattaché au
    précédent du même fichier : seul, son vecteur ne veut rien dire."""
    sortie: list[Morceau] = []
    for m in morceaux:
        if (sortie and len(m.texte) < config.TAILLE_MIN
                and sortie[-1].source == m.source):
            p = sortie[-1]
            sortie[-1] = Morceau(p.texte + "\n\n" + m.texte, p.source, p.titre, p.type)
        else:
            sortie.append(m)
    return sortie


# ── Markdown ─────────────────────────────────────────────────────────────
RE_TITRE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def decouper_markdown(texte: str, source: str) -> list[Morceau]:
    sections: list[tuple[list[str], list[str]]] = []
    chemin: list[str] = []
    lignes: list[str] = []
    dans_code = False

    for ligne in texte.splitlines():
        if ligne.strip().startswith("```"):
            dans_code = not dans_code
        m = None if dans_code else RE_TITRE.match(ligne)
        if m:
            if lignes:
                sections.append((chemin.copy(), lignes))
            niveau = len(m.group(1))
            chemin = chemin[:niveau - 1] + [m.group(2).strip()]
            lignes = []
        else:
            lignes.append(ligne)
    if lignes:
        sections.append((chemin.copy(), lignes))

    morceaux = []
    for chemin_s, lignes_s in sections:
        corps = "\n".join(lignes_s).strip()
        if not corps:
            continue
        titre = " > ".join(chemin_s) or Path(source).stem
        for bout in recouper(corps):
            morceaux.append(Morceau(f"[{titre}]\n{bout}", source, titre, "markdown"))
    return morceaux


# ── Python ───────────────────────────────────────────────────────────────
def decouper_python(texte: str, source: str) -> list[Morceau]:
    try:
        arbre = ast.parse(texte)
    except SyntaxError:
        return []
    nom = Path(source).name
    morceaux = []

    doc = ast.get_docstring(arbre)
    if doc:
        for bout in recouper(doc):
            morceaux.append(Morceau(f"[{nom}]\n{bout}", source, nom, "python"))

    for noeud in ast.walk(arbre):
        if isinstance(noeud, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            d = ast.get_docstring(noeud)
            if d and len(d) >= config.TAILLE_MIN:
                titre = f"{nom} > {noeud.name}"
                for bout in recouper(d):
                    morceaux.append(Morceau(f"[{titre}]\n{bout}", source, titre, "python"))

    if config.INDEXER_CONSTANTES:
        morceaux.extend(constantes_python(arbre, texte, source, nom))

    # Blocs de commentaires d'au moins 2 lignes (les règles datées y sont)
    bloc, debut = [], 0
    for i, ligne in enumerate(texte.splitlines() + [""], start=1):
        s = ligne.strip()
        if s.startswith("#") and not s.startswith("#!"):
            if not bloc:
                debut = i
            bloc.append(s.lstrip("#").strip())
        else:
            bloc = [b for b in bloc if b.strip("-─═=*#~ ")]   # lignes décoratives
            corps = "\n".join(bloc).strip()
            if len(bloc) >= 2 and len(corps) >= config.TAILLE_MIN:
                titre = f"{nom} > commentaire l.{debut}"
                for bout in recouper(corps):
                    morceaux.append(Morceau(f"[{titre}]\n{bout}", source, titre, "python"))
            bloc = []
    return morceaux


LITTERAUX = (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Call, ast.BinOp)


def constantes_python(arbre: ast.Module, texte: str, source: str, nom: str) -> list[Morceau]:
    """Constantes de module (NOM = valeur) : seuils, listes de statuts, tables
    de règles. Une liste d'appels dict(...) donne un morceau par élément
    (une règle = un morceau, titré par son id) ; le reste est regroupé dans
    un morceau « constantes » par fichier."""
    morceaux, simples = [], []
    for n in arbre.body:
        if not (isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(n.value, LITTERAUX)):
            continue
        cible = n.targets[0] if isinstance(n, ast.Assign) else n.target
        if not (isinstance(cible, ast.Name) and cible.id.isupper()):
            continue                          # seulement les CONSTANTES
        if isinstance(n.value, ast.Call) and not isinstance(n.value.func, ast.Name):
            continue                          # Path(...).parent etc. : pas une donnée
        seg = ast.get_source_segment(texte, n) or ""
        elements = n.value.elts if isinstance(n.value, (ast.List, ast.Tuple)) else []
        if elements and all(isinstance(e, (ast.Call, ast.Dict)) for e in elements):
            for e in elements:
                bout = ast.get_source_segment(texte, e) or ""
                ident = re.search(r"""id\s*[=:]\s*["']([^"']+)""", bout)
                titre = f"{nom} > {cible.id}" + (f" {ident.group(1)}" if ident else "")
                morceaux.append(Morceau(f"[{titre}]\n{bout}", source, titre, "python"))
        elif len(seg) <= config.TAILLE_MORCEAU:
            simples.append(seg)
    if simples:
        titre = f"{nom} > constantes"
        for bout in recouper("\n".join(simples)):
            morceaux.append(Morceau(f"[{titre}]\n{bout}", source, titre, "python"))
    return morceaux


# ── SQL ──────────────────────────────────────────────────────────────────
RE_VUE = re.compile(r"CREATE\s+(?:TEMP\s+)?VIEW\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+)", re.I)


def decouper_sql(texte: str, source: str) -> list[Morceau]:
    """Un morceau par instruction : ses commentaires + le nom de la vue."""
    nom = Path(source).name
    morceaux = []
    for instr in texte.split(";"):
        commentaires = [l.strip()[2:].strip() for l in instr.splitlines()
                        if l.strip().startswith("--")]
        commentaires = [c for c in commentaires if c.strip("-─ =")]
        if len(" ".join(commentaires)) < config.TAILLE_MIN:
            continue
        vue = RE_VUE.search(instr)
        titre = f"{nom} > {vue.group(1)}" if vue else nom
        corps = "\n".join(commentaires)
        for bout in recouper(corps):
            morceaux.append(Morceau(f"[{titre}]\n{bout}", source, titre, "sql"))
    return morceaux


DECOUPEURS = {".md": decouper_markdown, ".py": decouper_python, ".sql": decouper_sql}


def ingerer(sources=None) -> list[Morceau]:
    tous: list[Morceau] = []
    for racine, f in lister_fichiers(sources):
        texte = f.read_text(encoding="utf-8", errors="replace")
        source = f"{racine.name}/{f.relative_to(racine).as_posix()}"
        tous.extend(fusionner_petits(DECOUPEURS[f.suffix](texte, source)))
    # dédoublonnage exact (un même texte dans deux fichiers)
    vus, uniques = set(), []
    for m in tous:
        if m.id not in vus:
            vus.add(m.id)
            uniques.append(m)
    return uniques


def ecrire(morceaux: list[Morceau], chemin: Path | None = None) -> Path:
    chemin = chemin or config.FICHIER_MORCEAUX
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", encoding="utf-8") as f:
        for m in morceaux:
            f.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")
    return chemin


def lire(chemin: Path | None = None) -> list[Morceau]:
    chemin = chemin or config.FICHIER_MORCEAUX
    with chemin.open(encoding="utf-8") as f:
        return [Morceau(**json.loads(l)) for l in f if l.strip()]
