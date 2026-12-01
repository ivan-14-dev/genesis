# GI-01 — un GPT qui reçoit une consigne et le texte, pas le verdict

**Résultat du 29 novembre 2026 : sortie ouverte implémentée, transfert insuffisant.**
Contrairement à [GC-01](GENERATION-GC01.md), le modèle ne reçoit ni plan de réponse,
ni graphe, ni leçon utilisateur. Il génère les prochains jetons sans catalogue de
phrases. L'interface `write` produit explicitement un **brouillon non vérifié** ;
elle n'est pas activée dans le chat. Aucun document de l'utilisateur n'est enregistré.

Depuis la racine du dépôt :

```sh
python3 -m genesis write --model docs/science/instruction-gi01/models/local \
  --instruction 'Quelle est la valeur de Rocaille ?' --text 'Le dossier Rocaille retient argile. Le dossier Serre retient limon.'
```

`--stdin` lit le document sur l'entrée standard ; `--json` distingue `draft`,
`limit`, `invalid`, `empty`. Le modèle utilise les octets UTF-8 et les fusions BPE.
Le candidat peut aussi émettre un des 32 identifiants locaux (forme exacte, positions
en caractères dans le document). Ce sont des occurrences possibles, **pas** des
preuves que le mot répond à la consigne. Aucune commande issue du texte n'est exécutée.
Limites : 4 096 caractères par entrée, fenêtre effective 128 jetons, 48 jetons de sortie.
Un contexte trop long est refusé, pas silencieusement tronqué.

| Épreuve (24 paires avec les valeurs échangées) | BPE seul | BPE + adresses |
|---|---:|---:|
| Extraire la bonne valeur dans les deux textes | 0 | 2 |
| Écrire le titre `nom — valeur` | 0 | 1 |
| Rédiger la phrase attendue | 0 | 2 |
| Donner les deux entrées en liste dans l'ordre demandé | 0 | 0 |
| Signaler l'absence de la cible (24 demandes individuelles) | 16 | 22 |

Deux TinyGPT de **31 136 paramètres**, même initialisation, mêmes 1 080 exemples
synthétiques et 1 536 lots de quatre. Un thread, pic RSS d'entraînement 36 980 Kio.
Trois sujets réservés : musique, jardins, tissus. Pas d'URL, de corpus téléchargé,
de données personnelles ou de comparaison mesurée avec un modèle commercial.
Les seuils annoncés n'ont pas été atteints.

Sur les huit consignes ouvertes, le candidat ne résout **aucune** à la relecture.
Pour l'ouverture d'une salle il répond « NonLonretientretientplus » au lieu de
retenir l'horaire révisé. Pour la fonction Python, aucun texte valide. Une sortie
terminée n'est pas nécessairement intelligible. Même sur un rejeu diagnostique des
groupes d'entraînement 0, 10, …, 110, il ne restitue aucune des 24 listes : le
problème ne se limite pas à des sujets inconnus. Le réseau peine à sélectionner et
recopier des groupes de mots ; le budget d'entraînement ne fonde aucune conclusion
sur ce que ferait un modèle plus grand.

Suite : [GI-02 — apprendre à extraire un passage avant de rédiger](INSTRUCTION-GI02.md).

[Protocole prospectif](instruction-gi01/protocole.md) · [réserve](instruction-gi01/reserve.json) ·
[entraînement](../../tools/train_instruction.py) · [évaluation](../../tools/evaluate_instruction.py) ·
[tests](../../tests/test_instruction.py) · [diagramme éditable](instruction-gi01/instruction.drawio) ·
[aperçu](instruction-gi01/instruction.svg).
[Mesure brute](instruction-gi01/mesure/rapport.json) et [prédictions complètes](instruction-gi01/mesure/predictions.jsonl.gz),
SHA-256 des prédictions `612e8fb174c5a8a23e5d51e0d8459fe263de6045ea9315b65cb33acf9159e714` ;
[trace des deux entraînements](instruction-gi01/models/entrainement.json), avec empreintes des modèles.

Reproduction Linux, sorties inexistantes :

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 180s prlimit --as=536870912 -- \
  python3 -m tools.train_instruction --out gi01-modeles
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 180s prlimit --as=536870912 -- \
  python3 -m tools.evaluate_instruction --models gi01-modeles --out gi01-mesure
```
