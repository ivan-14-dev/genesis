"""GI-04 training data only. No evaluation files or model outputs are opened here."""
import argparse
import json
from pathlib import Path
import random

from tools.study_instruction_adaptation import STUDY as GI03
from tools.train_instruction import training_groups


EVENTS = "concert match débat cours défilé salon spectacle repas".split()
REASONS = ("la neige", "une bourrasque", "le verglas", "un orage", "une averse", "la marée",
           "le brouillard", "la crue", "une panne", "un contretemps", "le vent froid", "la forte pluie")
QUESTIONS = (
    "Pourquoi le {e} est-il retardé ?", "Pourquoi a-t-on repoussé le {e} ?",
    "Qu'est-ce qui explique le retard du {e} ?", "Donne le motif du report du {e}.",
    "Quel obstacle empêche le {e} de commencer ?", "Quelle raison donne-t-on pour le {e} ?",
    "Le {e} est décalé : à cause de quoi ?", "Pour quel motif le {e} a-t-il pris du retard ?",
    "D'où vient ce retard pour le {e} ?", "Qu'est-ce qui a provoqué le report du {e} ?",
)
CLAUSES = (
    "On repousse le {e} à cause de {r}.", "Le {e} est décalé. Motif : {r}.",
    "Pour le {e}, l'obstacle est {r}.", "Côté {e}, c'est {r} qui impose un délai.",
    "C'est {r} qui empêche le {e} de commencer.", "Le {e} est repoussé ; en cause : {r}.",
    "Motif du retard pour le {e} : {r}.", "On invoque {r} pour différer le {e}.",
    "Le {e} n'aura pas lieu à l'heure prévue : {r}.", "Si le {e} tarde, c'est à cause de {r}.",
)
CODE_REQUESTS = (
    "Avec le nom fourni, écris une fonction Python qui {op}.",
    "Une fonction en Python pour {inf}, avec le nom indiqué.",
    "Code en Python : {inf}. Le texte donne le nom de la fonction.",
    "Donne la définition Python demandée : {inf}, argument x.",
    "J'ai besoin d'une fonction nommée comme indiqué pour {inf}.",
    "Écris seulement le code Python qui permet de {inf}.",
    "Utilise ce nom pour une fonction qui {op}.",
    "En Python, comment définir une fonction qui {op} ?",
)
OPERATIONS = (
    (("renvoie le double de x", "doubler x"), ("calcule deux fois x", "multiplier x par deux"),
     ("renvoie x multiplié par 2", "obtenir le double de x"), ("additionne x à lui-même", "additionner x et x")),
    (("renvoie le carré de x", "élever x au carré"), ("calcule x fois x", "multiplier x par lui-même"),
     ("renvoie x à la puissance deux", "obtenir le carré de x"), ("élève x au carré", "calculer x au carré")),
)


def varied_rows():
    with (GI03 / "train.jsonl").open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)
    rng = random.Random(101)
    for i in range(120):
        a, b = rng.sample(EVENTS, 2)
        x, y = rng.sample(REASONS, 2)
        forms = rng.choices(CLAUSES, k=2)
        ordered = rng.randrange(2)
        target = rng.randrange(2)
        q = rng.choice(QUESTIONS).format(e=(a, b)[target])
        for vx, vy in ((x, y), (y, x)):
            lines = [forms[0].format(e=a, r=vx), forms[1].format(e=b, r=vy)]
            yield {"instruction": q, "document": " ".join(lines[::-1] if ordered else lines),
                   "answer": (vx, vy)[target]}
        template = rng.choice(CODE_REQUESTS)
        name = f"outil_{i}"
        for op, token in zip(OPERATIONS, ("2", "x")):
            finite, infinitive = rng.choice(op)
            yield {"instruction": template.format(op=finite, inf=infinitive), "document": name,
                   "answer": f"def {name}(x):\n    return x * {token}"}


def old_rows():
    for group in training_groups():
        for q, doc, target in group:
            yield {"instruction": q, "document": doc, "answer": target}


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("varie.jsonl", varied_rows()), ("revision.jsonl", old_rows())):
        with (out / filename).open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out)
