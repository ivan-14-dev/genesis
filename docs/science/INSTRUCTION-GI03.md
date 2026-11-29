# GI-03 — enseigner par des exemples, sans programmer le domaine

`genesis adapt` entraîne une **copie** du rédacteur neuronal sur un fichier
local choisi explicitement. Les seules entrées sont une consigne, un éventuel
document et la réponse souhaitée. Aucune liste de métiers, d'opérations ou de
types de réponses dans [l'adaptateur](../../genesis/lm/instruction_adaptation.py).
Le modèle de 31 136 paramètres reste un prototype, pas un assistant généraliste.

Suite : [GI-04 — mesurer les paraphrases séparément et réduire l'oubli avec `--replay`](INSTRUCTION-GI04.md).

## Utiliser le candidat publié

Depuis la racine du dépôt, sans réentraînement :

```sh
python3 -m genesis write --model docs/science/instruction-gi03/model \
  --instruction 'Pourquoi reporte-t-on le bal ?' \
  --text 'Le forum est reporté à cause de la poussière. Le bal est reporté à cause de la bruine.'
```

Le brouillon est `la bruine` ; si on échange les causes des deux reports il
devient `la poussière`. Avec `--instruction 'Écris en Python la fonction indiquée
qui double x.' --text 'ambre'`, **les mêmes poids** rédigent :

```python
def ambre(x):
    return x * 2
```

Le code est du texte généré : Genesis ne l'exécute pas. `write --json` conserve
le statut de brouillon. Il ne faut pas utiliser `--spans` avec cette copie : le
lecteur [GI-02](INSTRUCTION-GI02.md) est une expérience distincte.

## Enseigner une autre tâche

Fournir un fichier JSONL UTF-8 : un objet par ligne, sans ligne vide. Par exemple :

```json
{"instruction":"Propose un titre bref.","document":"On répare la verrière du musée.","answer":"Réparation de la verrière"}
```

`document` peut être omis. Plusieurs tâches peuvent figurer dans le même fichier.
Un seul exemple illustre le format ; il ne suffit pas à démontrer l'apprentissage.
La commande ci-dessous reproduit l'étude avec nos **384 exemples synthétiques** ;
pour changer de tâche, remplacer `--examples` par un autre fichier autorisé et
choisir un **nouveau** chemin `--out`. L'adaptation bornée nécessite Linux.

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 180s prlimit --as=536870912 -- \
  python3 -m genesis adapt --model docs/science/instruction-gi01/models/local \
  --examples docs/science/instruction-gi03/train.jsonl --out gi03-candidat --steps 1152
```

L'original n'est ni modifié ni activé. Lire la copie avec `write --model
gi03-candidat`. Le reçu contient les empreintes des données et des poids, pas
les exemples. **Les poids peuvent mémoriser les exemples** : ne pas fournir
de conversations privées ou de secrets et ne pas diffuser un modèle entraîné
sur des données non partageables. Pas d'envoi réseau ni de lecture implicite
de l'historique ou d'autres fichiers.

Le lecteur parcourt le fichier ligne par ligne et conserve uniquement un jeu
borné de séquences encodées pour les tirages. Plafonds : 8 Mio pour le fichier,
32 Kio par ligne, 2 048 exemples, limites du [rédacteur GI-01](INSTRUCTION-GI01.md)
et 1 à 1 200 mises à jour de quatre exemples. Un dépassement refuse le fichier
avant tout entraînement ; pas de troncature silencieuse. Un thread numérique,
512 Mio d'espace virtuel au maximum. Le tokenizer, les adresses de mots et
l'architecture ne changent pas ; la perte porte sur la réponse et son arrêt.

## Résultats, dont l'oubli

Les données de réserve ont des événements, causes et noms de fonction absents
du train. Pour la lecture, les deux valeurs sont échangées sans changer la
question ; pour le code, la consigne passe de « doubler » à « mettre au carré »
sans changer le nom de la fonction. Il faut produire **les deux réponses
entières** avec arrêt. Le témoin est le parent GI-01 sur les mêmes entrées.

| Épreuve (paires) | Parent GI-01 | Copie GI-03 |
|---|---:|---:|
| Cause du report, formulations familières | 0/6 | 6/6 |
| Cause du report, formulations nouvelles | 0/6 | 0/6 |
| Petite fonction Python, formulations familières | 0/6 | 6/6 |
| Petite fonction Python, formulations nouvelles | 0/6 | 0/6 |

Ce résultat sépare le réemploi de **contenus nouveaux** de la compréhension
d'une **formulation nouvelle**. L'essai de lecture change aussi la formulation
de la note, pas uniquement celle de la question. Sur « Qu'est-ce qui retarde
le ballet ? » la copie répond `carnaval` dans les deux textes au lieu de changer
de cause. Une fonction équivalente écrite différemment pourrait ne pas passer
la comparaison stricte ; les échecs bruts comprennent aussi du texte invalide.
Sur les six demandes ouvertes antérieures, **aucune réponse ne satisfait le
critère entier** : `annonce` donne un indice mais n'explique pas le changement
de quai. Ce sont des contrôles connus, pas six nouveaux succès possibles de
transfert en aveugle.

Sur le rejeu historique GI-01 de 24 paires par consigne, valeur/titre/phrase/liste
passent respectivement de **2/1/2/0** à **0/0/0/0** ; les absences correctement
signalées passent de **22/24 à 0/24**. Ces anciennes données sont évaluées,
jamais remises dans l'apprentissage de cette copie. L'adaptation sans rappel
d'anciennes tâches a donc un coût mesuré. Les seuils de transfert ne sont pas
atteints ; **aucune promotion dans le chat, le serveur ou l'API**.

## Preuves et répétition

[Protocole prospectif interne](instruction-gi03/protocole.md) ·
[fichier d'entraînement](instruction-gi03/train.jsonl) ·
[groupes réservés](instruction-gi03/reserve.json) ·
[génération des données et mesure](../../tools/study_instruction_adaptation.py) ·
[tests](../../tests/test_instruction_adaptation.py) ·
[diagramme éditable](instruction-gi03/adaptation.drawio) et [aperçu](instruction-gi03/adaptation.svg).

Une adaptation de 1 152 mises à jour, graine 79, **12,48 s et 37 916 Kio de pic
RSS** sur la machine de l'étude. Le [reçu](instruction-gi03/model/adaptation.json)
identifie le parent, le fichier d'exemples et le candidat (poids SHA-256
`c1273efc3abd73ea1dc1bd2884996a3747e271f17affa93ffd4695f54cc1096d`).
[Rapport](instruction-gi03/mesure/rapport.json) et
[270 prédictions appariées des deux modèles](instruction-gi03/mesure/predictions.jsonl.gz),
SHA-256 `13c9197e65fe107b7f339c5e96dc0b379f50a224015ed2a20daca456f09ae524`.
Pour remesurer la copie après la commande ci-dessus :

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 180s prlimit --as=536870912 -- \
  python3 -m tools.study_instruction_adaptation evaluate --model gi03-candidat --out gi03-mesure
```
