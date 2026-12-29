# GI-04R — un guide de reformulation, sans changer les poids

Sur des consignes Python rédigées séparément, **le même GPT** passe de 0 à
**16 réponses exactes sur 24**, soit **5 paires entièrement correctes sur 12**.
Le guide conserve sur ce parcours les réussites antérieures du candidat GI-04,
mais il réécrit à tort deux demandes sur huit hors tâche. **Le seuil de
qualification n'est pas atteint.** L'option reste expérimentale et inactive
par défaut.

Étape suivante : [GI-05 — lecture avec extrait à l'appui et mesure des abstentions](LECTURE-GI05.md).

## Essayer

Depuis la racine du dépôt :

```sh
d=docs/science/instruction-gi04
python3 -m genesis write --model "$d/models/revision" --paraphrases "$d/data/varie.jsonl" \
  --instruction 'Comment définir en Python, sous le nom indiqué, la fonction qui associe à x le double de x ?' \
  --text quartz --json
```

Le résultat est un brouillon `def quartz(x):` suivi de `return x * 2` ; avec
« le carré de x » il renvoie `x * x`. `wording.status` dit si la consigne a
été reformulée, `instruction_used` montre celle qui a réellement été envoyée
au GPT et `examples_sha256` identifie les exemples. Sans `--json`, une
reformulation est affichée avant le brouillon. Aucune commande n'est exécutée.
Omettre `--paraphrases` pour obtenir la réponse neuronale directe.

## Ce que le mécanisme fait et ne fait pas

Le [guide](../../genesis/lm/instruction_wording.py) lit en mémoire un JSONL
d'exemples explicitement fourni, avec les mêmes plafonds que `adapt` (2 048
lignes, 8 Mio). Il ne lit ni conversations ni réserve. Seuls sont indexés les
exemples dont le document est un identifiant unique réutilisé comme mot entier
dans la réponse. Il groupe les réponses qui ont la même forme après retrait de
cet identifiant. Il faut au moins deux formes contrastées, illustrées chacune
par deux noms et deux consignes. Dans ces données : deux formes, 69 formulations
distinctes et 46 indices lexicaux contrastifs.

Un mot ou une paire de mots est un indice s'il se trouve dans plusieurs consignes
différentes d'une seule forme. Quand la demande partage du vocabulaire de
contexte et qu'une seule forme est soutenue, le guide reprend la première
consigne illustrée non ambiguë de cette forme. Pour un texte suivi, une demande
déjà illustrée, des indices contradictoires ou certains marqueurs français de
négation, il conserve la demande originale. **Ce n'est pas un refus** : le
GPT inchangé peut toujours produire un mauvais brouillon. Le guide ne retourne
jamais la réponse d'un exemple. Il ne contient pas de fonctions « doubler » ou
« mettre au carré » ; les indices et les formes viennent des exemples, la
génération des poids neuronaux gelés de [GI-04](INSTRUCTION-GI04.md).

## Mesures

| Épreuve (mêmes entrées et mêmes poids) | Sans guide | Avec guide |
|---|---:|---:|
| Python : reformulations de la réserve GI-04 **déjà connue** | 0/12 paires | 11/12 paires |
| Python : supplément **inédit**, deux opérations correctes pour le même nom | 0/12 paires | 5/12 paires |
| Même supplément, demandes prises individuellement | 0/24 | 16/24 |
| Lecture : question et document nouveaux de GI-04 | 0/12 paires | 0/12 paires |
| Règle gauche/droite annoncée dans la consigne | 0/6 paires | 0/6 paires |

Le supplément a été composé par le rédacteur de la réserve dans son contexte
séparé, sans train, poids ou résultats. Les demandes d'une paire sont liées :
16 réponses isolées ne signifient pas 8 paires réussies. Le guide intervient sur
17 des 24 entrées inédites. Pour le *demi-périmètre du carré*, il fait écrire
`x * x` au lieu de `2 * x` : l'indice « carré » ne suffit pas pour raisonner.
Sur huit demandes hors tâche, deux reformulations injustifiées (opposé de `x` ;
retrancher un au lieu de calculer un carré). Ni le seuil de 8/12 paires ni le
maximum d'une reformulation abusive ne sont atteints. Aucun réglage après cette
mesure. Retourner aux mots d'origine ne garantit pas non plus une réponse correcte.

Sur les 216 entrées historiques GI-01, le guide n'intervient **jamais** :
les sorties restent celles de GI-04, y compris ses erreurs. Sur le rejeu GI-03
les six paires de lecture et les six paires de code déjà réussies sont toutes
conservées ; deux autres paires de code deviennent correctes. **Pas de perte
supplémentaire mesurée**, pas de récupération automatique des acquis que le
précédent entraînement avait détruits. Les six questions ouvertes de GI-02
ne bénéficient pas de ce mécanisme. Ce n'est pas une compréhension générale de
Python, du français ou de nouvelles règles en conversation.

## Preuves

[Protocole prospectif de cette intervention](instruction-gi04/reformulation.md) ·
[supplément et cas hors tâche](instruction-gi04/supplement.json) ·
[évaluateur](../../tools/evaluate_instruction_wording.py) ·
[tests du guide](../../tests/test_instruction_wording.py) ·
[diagramme éditable](instruction-gi04/formulations.drawio) et [aperçu](instruction-gi04/formulations.svg).
[Rapport](instruction-gi04/mesure-reformulation/rapport.json) et
[458 demandes et leurs deux réponses](instruction-gi04/mesure-reformulation/predictions.jsonl.gz),
SHA-256 `97de6c373698472c87f163b5da3ecb3d606646444885dca59847b994853768d7`.
Manifeste du modèle inchangé : `2b466a55b58ff54fbc80d41e7e6c86cefffe82c634b68ab3f5e61905595c9fd3`.

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 180s prlimit --as=536870912 -- \
  python3 -m tools.evaluate_instruction_wording --out gi04r-mesure
```
