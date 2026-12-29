# GI-05 — lire la cause d'un retard dans une note

**9 réponses exactes sur 48 demandes inédites**, contre 0 pour le GPT GI-04
et 10 pour un témoin de proximité sans apprentissage. Aucun des 12 groupes
n'est entièrement résolu par le lecteur. Il s'abstient sur 11/12 notes sans
réponse exploitable, mais aussi sur 38/48 demandes qui avaient une réponse.
Le lecteur reste un pilote optionnel, sous les seuils de qualification.

## Utiliser le lecteur

Depuis la racine du dépôt :

```sh
python3 -m genesis extract-cause --model docs/science/lecture-gi05/model \
  --question 'Qu’est-ce qui a retardé le carénage ?' \
  --text 'Au chantier, un treuil grippé retarde le levage ; le carénage attendra à cause de la marée haute.' \
  --json
```

Le résultat est `la marée haute`, positions `[82, 96[` en caractères dans le
document original. `--stdin` accepte aussi une note ; `--event carénage` permet
de préciser un **mot déjà présent dans la question**, sans contourner le refus
des mentions absentes ou répétées dans la note. Les codes de sortie sont 0 pour
un extrait proposé, 1 pour `insufficient` et 2 pour une entrée ou un modèle
invalide. Les deux réponses possibles ont `verified: false`. Cette commande ne
conserve aucun document. Le [chat](../../README.md#chat-entry-point) propose aussi
le lecteur : dans ce cas, la note fait partie de l’historique de la conversation.

## Expérience

Le code délimite des passages commençant par un déterminant français (jusqu'à
six mots, dans la proposition du terme partagé ou une proposition voisine).
Le réseau natif de **21 330 paramètres** apprend à noter ces passages : position
par rapport à la cible, contexte des frontières et structure intérieure. Il
utilise les caractères originaux pour restituer l'extrait. Le réseau ne
génère pas l'explication, ne valide pas les causes dans le monde et n'effectue
pas de vérification logique. Une confiance inférieure à 0,65 ou un écart
inférieur à 0,08 entre les deux meilleures propositions déclenche l'abstention.
Les causes sans déterminant et les mots composés à traits d'union sont notamment
mal couverts. Limites : 4 096 caractères et 128 jetons lexicaux par entrée.

Dans chaque groupe, on pose deux questions sur les deux événements, puis on
échange leurs causes et on repose les deux questions. Une réussite de groupe
exige **les quatre réponses complètes** avec les bonnes positions pour les
lecteurs extractifs. Le GPT est jugé sur le texte complet et son arrêt. Le
témoin non appris utilise exactement les mêmes cibles et passages admissibles ;
il préfère la même proposition, les frontières lexicales et la proximité.

| Mesure | GPT GI-04 | Proximité | Lecteur GI-05 |
|---|---:|---:|---:|
| Nouveau lot : réponses individuelles / 48 | 0 | 10 | 9 |
| Nouveau lot : groupes entiers / 12 | 0 | 1 | 0 |
| Ancien lot GI-04 : réponses individuelles / 48 | 0 | 26 | 28 |
| Ancien lot GI-04 : groupes entiers / 12 | 0 | 5 | 3 |
| Demandes sans réponse : abstentions / 12 | 0 | 8 | 11 |

Un autre agent a écrit les douze nouveaux groupes sans voir les gabarits du
train ni les sorties ; ce n'est pas une évaluation humaine indépendante. Les
notes d'entraînement sont synthétiques et n'utilisent ni l'ancienne ni la
nouvelle réserve. Les mesures d'un groupe ne sont pas indépendantes.

Sur les 48 demandes inédites, GI-05 tente dix réponses : neuf correctes et un
extrait tronqué (`la panne du monte` pour `la panne du monte-charge`). Vingt
refus portent sur la cible ; dix-huit autres sur les passages concurrents ou
insuffisamment probables. Sur quatre notes où l'événement est nommé mais
son motif non fourni, il s'abstient trois fois ; à tort, il propose aussi
`Le conseil`. L'abstention ne garantit donc pas la fiabilité des autres réponses.

**Diagnostic assisté après ouverture du lot** : en indiquant le vrai nom avec
`--event` sur les mêmes 48 demandes, 13 réponses sont exactes au lieu de 9 ;
aucune ancienne réussite n'est perdue, mais toujours aucun groupe entier réussi.
Par exemple, dans « Sur le chantier, qu’est-ce qui a retardé le carottage ? »,
fournir `carottage` permet de répondre `un sentier inondé` malgré l'autre mot
partagé, « chantier ». Ces quatre gains ne sont pas des réponses autonomes.

## Preuves et répétition

[Protocole prospectif](lecture-gi05/protocole.md) · [réserve](lecture-gi05/reserve.json) ·
[entraînement et génération des notes](../../tools/train_cause_reader.py) ·
[évaluateur](../../tools/evaluate_cause_reader.py) · [tests](../../tests/test_cause_reader.py) ·
[diagramme éditable](lecture-gi05/lecture.drawio) et [aperçu](lecture-gi05/lecture.svg).
[Entraînement](lecture-gi05/model/entrainement.json) : 1 152 mises à jour,
graine 107, un thread, 3,12 s, pic RSS 42 668 Kio, plafond virtuel 512 Mio.
[Rapport](lecture-gi05/mesure/rapport.json) et [108 entrées, trois prédictions chacune](lecture-gi05/mesure/predictions.jsonl.gz),
SHA-256 `f14a489c3de4f791f243393aa1525227f9c5913b1d6d70b974d314638a93b9b9`.
[Protocole assisté](lecture-gi05/cible-fournie.md) et [sorties avec et sans cible](lecture-gi05/mesure/cible-fournie.json),
SHA-256 `bec4f5e43a4a946ad093136ae535dec73ab8e6f25d4597ad55c795bad36c3b89`.

```sh
export GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1
timeout 180s prlimit --as=536870912 -- python3 -m tools.train_cause_reader --out gi05-modele
timeout 180s prlimit --as=536870912 -- python3 -m tools.evaluate_cause_reader --model gi05-modele --out gi05-mesure
timeout 180s prlimit --as=536870912 -- python3 -m tools.check_supplied_event --out gi05-assiste.json
```
