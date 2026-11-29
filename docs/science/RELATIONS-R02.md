# R-02 — répondre en reliant des faits cités

Dans le [diagnostic R-01](RAISONNEMENT-R01.md), LC-02 répondait « reçoit » pour les
deux plis de Lise. Le lecteur local R-02 répond **jade** en citant les phrases 1 et 4,
puis **mica** en citant 1 et 3 quand on échange les destinataires. C'est un rejeu connu.
Sur des histoires synthétiques distinctes, il suit deux ou trois relations et s'abstient
s'il manque une information. **Il ne comprend pas pour autant des formulations libres.**

## Essayer sur un clone

Depuis la racine du dépôt, sans serveur, base de données ni téléchargement :

```sh
python3 -m genesis reason --model docs/science/relations-r02/reader --text \
  'Lise reçoit le pli de Varo. Nils reçoit le pli de Tima. Le pli de Tima contient du mica. Le pli de Varo contient du jade. Quel matériau Lise trouvera-t-elle dans son pli ?'
```

Sans `--text`, entrer une histoire et sa question par ligne. Deux lignes ne partagent
aucun fait. `--json` restitue le statut, la réponse (ou `null`), les triplets et les
citations exactes : numéros de phrase à partir de 1 et positions `[début, fin[` en
caractères du texte original. Les statuts distinguent le format, la phrase ou la question
non reconnue, le maillon manquant et la bifurcation ambiguë. La commande est distincte
du chat, ne charge pas sa mémoire, et n'active pas de modèle dans ses interfaces.

## Résultats du 29 novembre 2026

| Épreuve | R-02 | Témoin |
|---|---:|---:|
| 24 paires : modifier un lien doit modifier la valeur ; les deux valeurs doivent être exactes | 24/24, preuves également exactes | LC-02 : 0/24, même sans exiger de preuve |
| Mêmes paires, ordre des phrases inversé | 24/24 avec preuve | LC-02 : 0/24 |
| Triplets extraits dans les 24 textes d'origine | 120/120 | Triplets annotés donnés au moteur : 24/24 paires |
| Maillon manquant / ambigu / clause non comprise | 24/24 de chaque, bon motif | LC-02 demande une précision dans 22/72 cas |
| Une flèche du trajet est retournée ; pas de déduction en sens inverse | 12/12 maillons manquants | — |
| Question équivalente, mais avec une tournure jamais démontrée (deux tournures sur les 24 histoires) | **0/24** | LC-02 : 4/24 valeurs |

Les 24 paires se répartissent entre **deux familles** (12 colis, 12 trajets). Noms,
valeurs et affectations sont réservés ; les formes syntaxiques sont apparentées à celles
des démonstrations. Les 96 présentations positives ne sont pas 96 expériences
indépendantes. Le contrôle par **table sans réseau** égale R-02 sur les 24 paires ;
les poids initiaux, avec les mêmes emplacements et plans, font 0/24. Le réseau
a donc appris ses étiquettes, **pas** démontré un avantage sur la table ni découvert
l'opération de raisonnement. Sur R-01, les textes avec ellipses, exceptions, élimination
et calcul restent hors couverture, y compris les deux badges que LC-02 lisait directement.

## Ce qui est appris et ce qui est programmé

Le [programme d'entraînement](../../tools/train_relation_reader.py) aligne les arguments
annotés sur la phrase : `Maia reçoit le pli de Jano` contient deux entités, `maia` et
`le pli de jano`, **pas** un simple lien entre deux personnes. Un MLP natif de 970
paramètres classe la relation et le sens des deux emplacements ; les noms ne sont pas
des entrées du MLP. À partir de 32 questions avec graphe et réponse, l'induction cherche
un unique chemin explicatif et aligne son départ et son éventuelle contrainte nominale
sur le texte. Les 80 phrases annotées donnent dix formes pour cinq relations ; les
questions donnent quatre formes. Aucune phrase de la réserve ne sert à l'entraînement.

Le [lecteur](../../genesis/lm/relation_reader.py) n'accepte que ces formes. Les mots simples,
les groupes `le/la NOM de NOM`, la segmentation, l'unicité à chaque étape et la jointure
orientée sont programmés. Un sac et un pli du même propriétaire restent distincts ;
deux plis tous deux nommés « le pli de Varo » n'ont pas d'identifiants distincts.
Le lecteur ne complète ni un pronom libre ni une clause inconnue. Maximum : 12 phrases,
4 096 caractères, trois relations. Ni génération générale, ni auto-modification.
[Schéma éditable](relations-r02/relations.drawio) · [Aperçu](relations-r02/relations.svg).

Suite : [GC-01 — apprendre une leçon d'un autre domaine et générer une réponse citée](GENERATION-GC01.md).

## Traçabilité

[Protocole antérieur à la mesure](relations-r02/protocole.md) ·
[apprentissage](relations-r02/entrainement.json) · [bundle gelé](relations-r02/reader/reader.json) ·
[évaluateur](../../tools/evaluate_relation_reader.py) · [tests ciblés](../../tests/test_relation_reader.py).
Une seule optimisation, 480 mises à jour, un thread, sous plafond de 512 Mio. Pic RSS :
34 144 Kio à l'entraînement, 34 256 Kio à l'évaluation. Pas de base personnelle.

| Preuve | SHA-256 |
|---|---|
| [Rapport](relations-r02/mesure/rapport.json) | `912ed637e4b5f3540d3fdd427459a4824909146958d7fa979b31a5cc157082e0` |
| [Textes, prédictions et corrigés](relations-r02/mesure/predictions.jsonl.gz) | `824e9b7b8f0a50b71b02f95f401232eab297aeaae8195746b3c764b10f03fab0` |
| [Poids](relations-r02/reader/roles.gnnw) | `624cacf9340468373f0ea7e0d00bb1565543a1564a0f341077878e5216b94d3f` |

Commandes de reproduction Linux (choisir deux répertoires de sortie inexistants) :

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 120s prlimit --as=536870912 -- \
  python3 -m tools.train_relation_reader --out r02-reader
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 120s prlimit --as=536870912 -- \
  python3 -m tools.evaluate_relation_reader --model r02-reader --out r02-mesure
```

Une reproduction de **l'inférence seule** peut utiliser le bundle livré à la place
de `r02-reader`. Les empreintes des modules effectivement chargés sont dans le rapport :
le dépôt de travail contient aussi des changements locaux du socle numérique. La
mesure de temps et le pic mémoire ne sont pas supposés identiques ailleurs. Avant
commit, un export isolé des seuls fichiers indexés a reproduit les scores et l'empreinte
des prédictions **sans réentraîner** ; la commande de dialogue y a aussi produit
`jade` [1, 4], puis `mica` [1, 3], puis `missing` sans reprendre les faits précédents.
