"""Reproduce the original Common-01 corpus; no network, chat transcripts or test prompts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "docs/science/common-01"
COLORS = ("sable", "rouge", "azur", "gris", "rose", "brun")
SHAPES = ("arc", "cercle", "pointe", "ovale", "trait")


def sources(split):
    if split not in {"train", "dev"}:
        raise ValueError("split must be train or dev")
    with (ROOT / "sources.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if row["split"] == split:
                yield row


def records(source, stage):
    place, item, unit = (source[k] for k in ("place", "item", "unit"))
    development = source["split"] == "dev"
    if stage == "prose":
        yield source["story"]
    for i in range(24):
        color, shape = COLORS[i % len(COLORS)], SHAPES[i % len(SHAPES)]
        label = place + chr(65 + i)
        n, m = 2 + i % 8, 1 + (i // 3) % 4
        fields = [f"Nom : {label}", f"Couleur : {color}", f"Motif : {shape}"]
        doc = "\n".join(fields[i % 3:] + fields[:i % 3])
        before = f"Le rendez-vous est à {place}."
        later = f"Correction : le rendez-vous est à {label}."
        if stage == "prose":
            yield f"{label} est le nom de notre {item}. Son motif est {shape} et sa couleur est {color}."
            yield f"{before} {later} La nouvelle destination est donc {label}."
            yield f"Nous comptons {n} {unit}, puis encore {m}. Cela fait {n + m} {unit}."
            continue
        if stage == "instruct":
            examples = (
                (("Quel nom est inscrit ?", "Comment se nomme la pièce ?"), doc, label),
                (("Indique uniquement la couleur.", "Quelle teinte lit-on ?"), doc, color),
                (("Donne le motif.", "Quel dessin figure sur la fiche ?"), doc, shape),
                (("Un titre : nom puis couleur.", "Titre de deux mots, nom puis teinte."), doc, f"{label} {color}"),
                (("Étiquette au format couleur / motif.", "Écris teinte / dessin."), doc, f"{color} / {shape}"),
                (("Résume en une phrase.", "Décris brièvement la pièce."), doc, f"{label} est {color}."),
                (("Les deux motifs sont-ils identiques ?", "Est-ce le même dessin ?"),
                 f"{label} : {shape}\n{place} : {SHAPES[(i + i % 2) % len(SHAPES)]}", "non" if i % 2 else "oui"),
                (("Où allons-nous maintenant ?", "Rappelle le dernier lieu choisi."), before + "\n" + later, label),
                (("Donne sa valeur.", "Quelle valeur faut-il retenir ?"), f"Deux mesures de {label} : {n} et {m}.",
                 "Quelle mesure ?"),
            )
        elif stage == "evidence":
            reason = f"Le trajet de {label} attend car le passage est fermé."
            examples = (
                (("Combien en tout ? Réponds en chiffres.", "Indique le total."), f"{place} reçoit {n} {unit} puis {m}.", str(n + m)),
                (("Combien restent ? Réponds en chiffres.", "Donne le stock final."), f"{place} a {n+m} {unit} et en livre {m}.", str(n)),
                (("Faut-il attendre ? Oui ou non.", "Une attente est-elle nécessaire ?"),
                 f"{label} est {color}. Tout objet {color} est marqué. Tout objet marqué doit attendre.", "oui"),
                (("Faut-il attendre ? Oui ou non.", "Une attente est-elle nécessaire ?"),
                 f"{label} est {color}. Aucun objet {color} ne doit attendre.", "non"),
                (("Cite la cause mot pour mot.", "Recopie la raison du retard."), reason, "le passage est fermé"),
                (("Quel motif a été retenu ?", "Quel est le dessin choisi ?"), f"La fiche de {label} donne seulement sa couleur : {color}.", "Non précisé."),
                (("Combien restent ?", "Donne le nombre restant."), f"{place} a {n} {unit}. La quantité livrée est inconnue.", "Non précisé."),
                (("Faut-il attendre ?", "Une attente est-elle nécessaire ?"), f"Seuls les objets marqués attendent. Le statut de {label} est inconnu.", "Non précisé."),
            )
        else:
            raise ValueError("unknown corpus stage")
        for wording, document, answer in examples:
            yield {"instruction": wording[int(development)], "document": document, "answer": answer}


def export(directory):
    directory.mkdir(parents=True, exist_ok=False)
    stats = {}
    for split in ("train", "dev"):
        for stage in ("prose", "instruct", "evidence"):
            name = f"{split}-{stage}.jsonl"
            h, counts = hashlib.sha256(), Counter()
            with (directory / name).open("xb") as out:
                for src in sources(split):
                    for row in records(src, stage):
                        data = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
                        counts[src["id"]] += 1
                        out.write(data)
                        h.update(data)
            stats[name] = {"sha256": h.hexdigest(), "records": sum(counts.values()), "sources": counts}
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(export(parser.parse_args().out), indent=2, sort_keys=True))
