# GC-01 — raisonner sur une leçon et formuler la réponse

Le pilote associe le [lecteur R-02](RELATIONS-R02.md) à un TinyGPT natif et accepte
les exemples d'un utilisateur pour travailler sur d'autres relations. L'utilisateur
choisit le domaine via la leçon et le style via `--style bref` ou `--style explique`.
Le graphe calcule la conclusion ; **ce n'est pas le GPT qui fait la déduction**.

```sh
python3 -m genesis reason --model docs/science/relations-r02/reader \
  --compose docs/science/generation-gc01/generator --lesson docs/science/generation-gc01/atelier.json \
  --text "Faro emploie Mira. Nacre est produit par Mira. Quel format donne l’outil employé par Faro ?"
```

Sortie observée : **« Les faits [1] puis [2] donnent nacre. »**, suivie des deux
phrases sources. `--json` sépare `answer` et `proof` de `generation`, qui contient
les jetons émis et le texte final. Sans `--text`, entrer une histoire et une question
par ligne. Pas de base personnelle, d'écriture de faits, de réseau ni d'activation
dans le chat. Le mode R-02 sans `--compose` reste inchangé.

Option de dialogue : [conserver une scène, simuler une hypothèse et corriger un fait](DIALOGUE-GC02.md).

## Changer de domaine sans modifier le code

Copier la [leçon atelier](generation-gc01/atelier.json). Chaque fait est un quadruplet
`[phrase, sujet, relation, objet]` ; chaque question est `[début, fin, réponse]`.
Donner des **faits de démonstration**, et non les faits que le lecteur est censé
connaître ensuite. L'induction aligne les arguments et cherche dans la démonstration
l'unique chemin vers la réponse. Deux moitiés de question peuvent se recombiner si
elles ont le même chemin, la même contrainte et les mêmes rôles de chaque côté de
la coupure. Une leçon qui contredit une signification existante est refusée.
Limites : 1–24 exemples de chaque type ; 64 formes maximum par répertoire de faits
ou de questions, un à trois liens fonctionnels, noms simples ou `le/la NOM de NOM`.
Le sens des nouvelles relations est fourni par les annotations, pas découvert seul.

## Ce qui a changé

Le [générateur](../../genesis/lm/grounded_reply.py) prédit librement le prochain jeton
jusqu'à une marque de fin, par argmax. Ses entrées sont le statut, le nombre de liens et
le style. Il n'a jamais vu les noms de l'histoire. Un contrôle **après** génération
vérifie la polarité, le style, les emplacements et l'ordre des références avant de
les lier au résultat réel. L'échec est explicite (`rejected`) ; aucune formule
préécrite ne remplace un échec en le faisant passer pour une génération. `not_applicable`
distingue le diagnostic programmé pour une phrase ou question non reconnue.

La syntaxe de sortie acceptée est volontairement fermée. Le réseau apprend à
formuler ces quelques énoncés, pas à inventer librement de la prose ; une table
pourrait les réaliser sans réseau. Les justifications détaillées reproduisent les
phrases citées, elles ne sont pas un récit inventé par le modèle.
[Diagramme éditable](generation-gc01/generation.drawio) · [Aperçu](generation-gc01/generation.svg).

## Mesure du 29 novembre 2026

| Épreuve | Résultat |
|---|---:|
| 24 paires nouvelles : conclusion inversée, preuves exactes et phrase correcte dans **les deux** styles | 24/24 |
| TinyGPT non entraîné sur le même raisonneur : mêmes conditions | 0/24 |
| Compréhension seule : R-02 gelé / leçons sans recombinaison / recombinaison sans leçon atelier / avec atelier | 0/24 · 0/24 · 16/24 · 24/24 |
| Liens absents, ambigus, faits non compris ou questions hors couverture | 96/96 abstentions de bon type dans les deux styles |
| Anciennes questions R-02 : 96 présentations positives ; les 24 anciennes paraphrases échouées | 96/96 conservées ; 24/24 récupérées |

Réserve synthétique : huit paires dans chacune de **trois familles**, avec d'autres
noms et des combinaisons de fragments non démontrées en entier. Elle ne mesure pas
la compréhension de mots ou de familles syntaxiques entièrement nouveaux. Les deux
anciennes formulations sont connues du développeur et réutilisent des fragments des
leçons : leur rejeu n'est **pas** une preuve de généralisation supplémentaire.
Sur les 96 négatifs, 48 reçoivent une clarification générée ; pour les 48 autres, le
système signale que le texte n'est pas compris, sans appeler le générateur. L'objectif
de génération cognitive générale ou de parité avec un assistant généraliste reste ouvert.

## Reproduction

[Protocole prospectif](generation-gc01/protocole.md) · [entraînement](../../tools/train_grounded_reply.py) ·
[évaluation](../../tools/evaluate_grounded_reply.py) · [tests](../../tests/test_grounded_reply.py).
[Trace d'entraînement](generation-gc01/entrainement.json) : 6 600 paramètres, 16 exemples
abstraits, 768 mises à jour, un thread et 34 252 Kio au pic RSS ; évaluation 34 188 Kio.
Quelques constructions de R-02 ont été extraites dans un [module partagé](../../genesis/lm/relation_lessons.py) ;
les anciens rapports conservent leurs empreintes originales.

| Preuve | SHA-256 |
|---|---|
| [Rapport](generation-gc01/mesure/rapport.json) | `3e98fa651b7801349ff89988641b2d23b4fc5d1441b167c540ee290b2d1aac70` |
| [Textes et prédictions brutes](generation-gc01/mesure/predictions.jsonl.gz) | `4bf81b9d1c8451fde31d77681edb446ff2dfe5bc1492e758e1ee541c06a75101` |
| [Poids du TinyGPT](generation-gc01/generator/speaker.gnnw) | `2e2d40503c5879334cec1828573b18861242c13df968572ac1270227541a40dc` |

Depuis la racine du dépôt sous Linux, choisir des sorties inexistantes :

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 120s prlimit --as=536870912 -- \
  python3 -m tools.train_grounded_reply --out gc01-modele
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 120s prlimit --as=536870912 -- \
  python3 -m tools.evaluate_grounded_reply --model gc01-modele --out gc01-mesure
```

Pour rejouer uniquement l'inférence, utiliser `--model docs/science/generation-gc01/generator`.
