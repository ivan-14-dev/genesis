# GI-04 — varier les demandes et réviser les anciens exemples

**La révision réduit l'oubli, mais ne rend pas la compréhension robuste.**
Sans révision, le candidat ne conserve aucune des 27 réussites de GI-01 sur
les mêmes cas. Avec révision il en conserve 16. Les deux candidats conservent
aussi les 12 paires que GI-03 avait apprises. Aucun n'atteint les seuils
annoncés pour les formulations écrites à part. Aucun changement dans le chat.

Suite : [GI-04R — ce que change un guide de reformulation à poids identiques](INSTRUCTION-GI04R.md).

## Utiliser la révision

`genesis adapt --replay CHEMIN.jsonl` remplace le quatrième exemple de chaque
lot par un ancien exemple autorisé. Le format est celui de [GI-03](INSTRUCTION-GI03.md).
Les deux fichiers **ensemble** restent limités à 2 048 exemples et 8 Mio.
Sans l'option, les tirages et le format du reçu restent ceux de GI-03. Les
poids et les empreintes des fichiers, pas leur contenu, sont conservés dans le
nouveau répertoire. Ne pas fournir de données privées : un modèle peut mémoriser
ses exemples.

Depuis la racine du dépôt, essayer le candidat déjà entraîné :

```sh
python3 -m genesis write --model docs/science/instruction-gi04/models/revision \
  --instruction 'Écris en Python la fonction indiquée qui double x.' --text 'orme'
```

Le brouillon définit `orme(x)` et renvoie `x * 2`. Il n'est ni exécuté ni
vérifié. C'est une formulation familière, pas l'une des demandes inédites réussies.

## Comparaison gelée

Le même TinyGPT de 31 136 paramètres part de GI-01 dans les deux entraînements.
Le jeu varié comporte 864 exemples : les 384 exemples de GI-03 et 480 exemples
où consigne, formulation du texte, ordre et opération varient. Le jeu de
révision comporte uniquement les 1 080 exemples **d'entraînement** de GI-01.
Le budget total est identique ; 1 152 tirages nouveaux sont **remplacés**, et
non ajoutés. Le test ne sépare donc pas l'effet du rappel de celui d'une moindre
exposition au nouveau train. Les poids sont gelés avant toute prédiction.

Un autre agent, dans un contexte séparé, a rédigé la nouvelle réserve sans
consulter le dépôt, les gabarits d'entraînement ou les sorties. Les noms et les
causes ont été contrôlés hors du train varié. Ce n'est pas un test externe
par des utilisateurs humains. Les mêmes 12 groupes sont réemployés dans les
conditions ci-dessous. On échange les causes (ou l'opération Python) et exige
les **deux** sorties exactes avec arrêt, pas la simple présence d'un mot.

| Réserve nouvelle, paires / 12 | Parent GI-01 | GI-03 | Varié | Varié + révision |
|---|---:|---:|---:|---:|
| Lecture, question et forme de note familières | 0 | 0 | 0 | 0 |
| Lecture, question nouvelle seule | 0 | 0 | 0 | 0 |
| Lecture, document nouveau seul | 0 | 0 | 0 | 0 |
| Lecture, les deux nouveaux | 0 | 0 | 0 | 0 |
| Code, demande familière / nouveau nom | 0 | 12 | 12 | 12 |
| Code, reformulation indépendante | 0 | 0 | 0 | 0 |

La lecture échoue même dans la première condition : les contenus ont changé
(notamment la longueur des causes). Ce résultat ne permet pas d'attribuer
l'échec de lecture aux seules paraphrases. Les anciennes phrases synthétiques
combinées avec de nouveaux articles donnent parfois « à cause de un … ».
Pour `orme`, la demande indépendante « Avec le nom du document, écris la
fonction Python complète qui renvoie le double de x. » produit une sortie
invalide. Le barème textuel ne prouve pas qu'aucune implémentation équivalente
ne serait possible ; il n'exécute jamais le code produit.

| Sur les anciens cas GI-01 | Parent (réussites / 24) | Varié (total / mêmes réussites) | Révision (total / mêmes réussites) |
|---|---:|---:|---:|
| Valeur | 2 | 1 / 0 | 1 / 1 |
| Titre | 1 | 0 / 0 | 0 / 0 |
| Phrase | 2 | 0 / 0 | 1 / 0 |
| Liste | 0 | 0 / 0 | 0 / 0 |
| Nom absent, réponse « Non précisé. » | 22 | 0 / 0 | 16 / 15 |

Sur les absences, **15** des 22 réussites initiales sont conservées et **une**
est nouvelle. Une phrase correcte sur un autre groupe ne compense pas la perte
des deux phrases auparavant réussies. Les 6 paires de lecture et les 6 de
Python du rejeu GI-03 sont conservées par les deux candidats. Pour les règles
gauche/droite définies dans la consigne à l'inférence, tous les modèles sont
à **0/6 paires**. À la relecture des six demandes ouvertes connues, aucun ne
satisfait le critère complet. Ces capacités restent à démontrer.

## Preuves et répétition

[Protocole prospectif](instruction-gi04/protocole.md) · [réserve](instruction-gi04/reserve.json) ·
[générateur de train](../../tools/prepare_instruction_replay.py) ·
[évaluateur](../../tools/evaluate_instruction_replay.py) ·
[tests du rappel](../../tests/test_instruction_adaptation.py) ·
[tests de notation](../../tests/test_instruction_replay_study.py) ·
[diagramme éditable](instruction-gi04/revision.drawio) et [aperçu](instruction-gi04/revision.svg).

Un thread, 512 Mio d'espace virtuel, graine 79. [Varié](instruction-gi04/models/varie/adaptation.json) :
13,89 s, pic RSS 37 876 Kio ; [révision](instruction-gi04/models/revision/adaptation.json) :
14,04 s, pic RSS 39 004 Kio. [Rapport](instruction-gi04/mesure/rapport.json) avec
identifiants des cas perdus/gagnés, empreintes des entrées et des modèles.
[426 entrées, quatre réponses par entrée](instruction-gi04/mesure/predictions.jsonl.gz),
SHA-256 `9bb14ef5f2bba58ff8c7163d0b1634eba65e336529bf121a9ef2a8f7aaf1bddb`.

Reproduction Linux dans des répertoires neufs ; les candidats ne sont pas activés :

```sh
export GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1
base=docs/science/instruction-gi01/models/local
data=docs/science/instruction-gi04/data
timeout 180s prlimit --as=536870912 -- python3 -m genesis adapt --model "$base" \
  --examples "$data/varie.jsonl" --steps 1152 --out gi04-modeles/varie
timeout 180s prlimit --as=536870912 -- python3 -m genesis adapt --model "$base" \
  --examples "$data/varie.jsonl" --replay "$data/revision.jsonl" --steps 1152 --out gi04-modeles/revision
timeout 180s prlimit --as=536870912 -- python3 -m tools.evaluate_instruction_replay \
  --models gi04-modeles --out gi04-mesure
```
