# GI-02 — sélectionner un passage avant de rédiger

**Le lecteur et le rédacteur ont réussi les quatre consignes sur les neuf paires de
notes structurées, mais aucune sur les neuf paires de prose nouvelle.** C'est un
progrès par rapport à [GI-01](INSTRUCTION-GI01.md), pas une démonstration de
compréhension générale. Le pilote reste local et facultatif ; le chat, l'API
et leurs modèles actifs ne changent pas.

Suite : [GI-03 — adapter un même rédacteur aux exemples choisis par l'utilisateur](INSTRUCTION-GI03.md).

## Essai depuis la racine du dépôt

```sh
python3 -m genesis write --spans --model docs/science/instruction-gi02/model \
  --instruction 'Liste Écho puis Miroir.' --text 'Miroir : sable gris. Écho : lune pâle.'
```

Le brouillon place `Écho : lune pâle` avant `Miroir : sable gris`, selon la consigne
et non l'ordre du document. `--stdin` lit le document à la place de `--text`.
`--json` inclut les passages proposés et leurs positions `[début, fin[` en
caractères dans le document original ; **ce ne sont pas des preuves du sens de
la réponse**. Si un nom demandé manque ou se répète, ou si le lecteur ne trouve
pas de passage unique, il peut renvoyer `insufficient` sans texte (code 1).
Un brouillon complet a le code 0 mais reste `verified: false`. Un texte trop long
est refusé sans troncature (4 096 caractères par entrée, 128 jetons lexicaux dans
le document, fenêtre du rédacteur de 128 jetons, sortie de 48 jetons au maximum).

## Ce qui a été appris et ce qui a été programmé

Le [lecteur](../../genesis/lm/span_instruction.py) apprend à étiqueter les jetons
à partir de phrases et de réponses fictives : début, intérieur ou hors passage.
Les 13 891 paramètres du lecteur et les 31 136 du TinyGPT sont appris séparément.
Le rédacteur reçoit d'abord des passages de référence à l'entraînement, puis ceux
du lecteur en utilisation normale. Il peut copier tout un passage ou émettre
des octets BPE ; il n'appelle pas une fonction par domaine ou par type de réponse.

Sont **programmés** : le repérage d'un ou deux noms à majuscule, la recherche
dans la même proposition, le refus des passages discontinus et les adresses
locales de copie. Les exemples d'entraînement enseignent quatre formats de sortie.
Rien ici n'apprend à décider quand appeler le raisonneur de Genesis, à résoudre
des renvois entre phrases ni à rédiger librement sur tous les sujets.

## Mesure sur la réserve gelée

18 groupes synthétiques répartis entre archives, céramique et cartes du ciel.
Dans une paire, les valeurs sont permutées : il faut réussir **les deux versions**
avec le texte entier attendu et l'arrêt du modèle. Pour GI-02 il faut aussi les
positions exactes de tous les passages dans les deux textes. Les quatre consignes
portent sur les mêmes documents ; il ne s'agit pas de 72 groupes indépendants.

| Épreuve | GI-01 gelé | GI-02 | Même rédacteur, passages exacts fournis |
|---|---:|---:|---:|
| Valeur seule (paires) | 2/18 | 9/18 | 9/18 |
| Titre (paires) | 2/18 | 9/18 | 18/18 |
| Phrase (paires) | 0/18 | 9/18 | 18/18 |
| Liste dans l'ordre demandé (paires) | 0/18 | 9/18 | 18/18 |
| Nom absent : pas de valeur inventée | 14/18 | 18/18 | non applicable |

GI-01 écrit « Non précisé. » 14 fois et se trompe quatre fois sur les absences.
GI-02 s'abstient 18 fois ; ce ne sont pas 18 phrases apprises. Les 72 autres
abstentions de GI-02 portent sur des documents de prose qui **contiennent** la
réponse et comptent comme des échecs. Le seuil fixé de 14/18 paires par consigne
n'est pas atteint ; pas de promotion du modèle.

Le contrôle à passages fournis sépare deux problèmes : sur la prose, le rédacteur
produit alors tous les titres, phrases et listes, mais renvoie un texte vide pour
la demande de valeur. Cette partie du lot change aussi la formulation de la
question directe (« Quel intitulé est associé à … ? ») et le choix de l'entrée
interrogée : la différence n'est pas attribuable à la seule prose. Les six
consignes ouvertes (lecture ordinaire, calcul, rédaction, code et résumé) ne
reçoivent **aucune réponse utile**, avec l'un ou l'autre modèle ; GI-02 refuse
les six. Aucun modèle commercial n'a servi de juge ni de témoin.

## Budget, preuves et répétition

[Protocole prospectif interne](instruction-gi02/protocole.md) ·
[réserve et critères ouverts](instruction-gi02/reserve.json) ·
[entraîneur](../../tools/train_span_instruction.py) ·
[évaluateur](../../tools/evaluate_span_instruction.py) ·
[tests](../../tests/test_span_instruction.py) ·
[diagramme éditable](instruction-gi02/lecture.drawio) et [aperçu](instruction-gi02/lecture.svg).

120 groupes d'entraînement, 1 920 exemples du rédacteur, 1 152 mises à jour de
chaque réseau, un seul thread, plafond d'espace virtuel de 512 Mio. Le premier
entraînement a pris 10,53 s avec un pic RSS de 47 492 Kio sur la machine de
l'essai. Aucun corpus externe, conversation ni téléchargement de modèle. La
[trace d'entraînement](instruction-gi02/model/entrainement.json) conserve l'empreinte
de l'entraîneur exécuté ; depuis, son unique changement remplace une variable
locale inutilisée par `_`. Le manifeste des poids a pour SHA-256
`a8242c650ae1a2ebdc86dbbc94bddffb6bceaa5fb17774353af04dddcc586d39`.

[Rapport](instruction-gi02/mesure/rapport.json) ·
[prédictions intégrales](instruction-gi02/mesure/predictions.jsonl.gz), SHA-256
`4b3e60a0b99c9b93e22dfc315b4b909fadd97499fa6f3eb309630ae149b5206b`.
Pour répéter sous Linux, choisir deux répertoires de sortie inexistants :

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 180s prlimit --as=536870912 -- \
  python3 -m tools.train_span_instruction --out gi02-modele
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 180s prlimit --as=536870912 -- \
  python3 -m tools.evaluate_span_instruction --model gi02-modele --out gi02-mesure
```
