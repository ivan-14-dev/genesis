# GC-02 — essayer une hypothèse sans la prendre pour un fait

Le [générateur GC-01](GENERATION-GC01.md) peut maintenant être utilisé avec une
mémoire de travail locale. Une question porte sur la scène en cours ; « et si »
explore une alternative **sans l'enregistrer** ; « corrige » révise effectivement
le fait et recalcule la dernière conclusion. Aucun entraînement supplémentaire.

Depuis la racine du dépôt :

```sh
python3 -m genesis reason --model docs/science/relations-r02/reader \
  --compose docs/science/generation-gc01/generator --dialogue
```

Entrer une ligne à la fois :

```text
contexte : Lise reçoit le pli de Varo. Le pli de Varo contient du jade. Le pli de Tima contient du mica.
De quoi est rempli le pli qui aboutit chez Lise ?
Et si [1] : Lise reçoit le pli de Tima ?
De quoi est rempli le pli qui aboutit chez Lise ?
Corrige [1] : Lise reçoit le pli de Tima.
oublie
De quoi est rempli le pli qui aboutit chez Lise ?
```

Sorties observées : **jade** (faits 1 et 2), **mica** sous hypothèse (1 et 3),
**jade** à nouveau, puis **mica** après correction. Après « oublie », aucune réponse
n'est affirmée. Pour un autre domaine, ajouter `--lesson` comme dans GC-01.
Le mode par défaut sans `--dialogue` reste sans mémoire entre les lignes.

**Contrat.** Une nouvelle histoire complète, ou `contexte :` et des faits,
remplace atomiquement l'ancienne scène ; une entrée refusée la laisse intacte.
Une correction sans question préalable change le fait mais ne fabrique pas une
question. Seules la scène courante et la dernière question comprise vivent dans le
processus (jusqu'à 12 faits, 4 096 caractères par entrée). `--json` donne la
révision de la scène, le numéro du tour, et pour chaque source le numéro du fait
dans la scène, le tour d'origine, ses positions dans **ce tour** et sa nature
(`story`, `hypothesis`, `correction`). Les numéros de faits restent stables
lors des corrections. `oublie` efface la scène et la question, pas l'historique
du terminal de l'utilisateur. Aucune base ni mémoire permanente n'est créée.
Autre voie : [GI-01 — génération ouverte sur consigne, sans leçon ni graphe](INSTRUCTION-GI01.md).
[Source](../../genesis/lm/working_dialogue.py) · [diagramme éditable](generation-gc01/dialogue.drawio) ·
[aperçu](generation-gc01/dialogue.svg).

**Mesure interne du 29 novembre 2026.** Sur 12 conversations synthétiques de 10 tours
chacune : **12/12** parcours complets ; **72/72** conclusions, citations et formulations
égales au témoin à qui l'on redonne les faits explicites, avec l'origine et les positions
correctes dans les messages. Les révisions sont restées inchangées après les 12
hypothèses et les 12 corrections refusées ; les 12 oublis ont bien vidé le contexte.
Sans mémoire, la question seule ne donnait la réponse dans aucun des 12 cas. Ce sont
deux familles déjà enseignées, pas une preuve de raisonnement contrefactuel universel.
La règle de révision est programmée ; les poids du générateur restent ceux de GC-01.
Un thread, 34 264 Kio au pic RSS.

[Protocole](generation-gc01/protocole-dialogue.md) · [évaluateur](../../tools/evaluate_working_dialogue.py) ·
[tests d'isolation, d'ambiguïté et de bornes](../../tests/test_working_dialogue.py).
[Rapport](generation-gc01/dialogue/rapport.json), SHA-256
`0093f6b054e3c8027dc89f10385c3abf778203fc5d3ff774a97ea65698a8ed07` ;
[tous les tours synthétiques et les témoins](generation-gc01/dialogue/tours.jsonl.gz),
SHA-256 `1ea44728e94845d516f232bb00ce76e3c6041a8d1be53feac0d6af2a7079295d`.

Rejouer sans entraînement, avec une sortie inexistante :

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 120s prlimit --as=536870912 -- \
  python3 -m tools.evaluate_working_dialogue --out gc02-mesure
```
