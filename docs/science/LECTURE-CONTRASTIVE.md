# LC-01 — apprendre à changer de cible quand la consigne change

Ce lecteur neuronal local répond par **un mot présent dans le passage sélectionné** ou
demande une précision. L'utilisateur fournit la question et un ou deux passages. Ni la
source ni la réponse ne sont données au modèle à l'essai. Ce n'est pas un générateur de
résumés, de code ou de prose ; il ne remplace pas le moteur du chat.

## Essayer dans le dépôt

Depuis la racine du dépôt sous Linux, choisir un **nouveau** dossier pour les poids :

```sh
GENESIS_NN_THREADS=1 GENESIS_NN_BACKEND=c timeout 300s \
  python3 -m tools.contrast_reading --out runs/lecture-contrastive-lc01
python3 -m genesis.lm.contrast_reader --weights runs/lecture-contrastive-lc01/paired.gnnw \
  --passage "Le badge de Lina porte le code ocre." \
  --passage "Le badge de Sam porte le code azur." \
  --question "Quel code porte le badge de Sam ?"
```

Changer `Sam` en `Lina`, puis essayer `Quel est le code du badge ?`. `source` est
l'indice du passage (0 ou 1) ou `null`. Les accents et la casse du mot copié sont
conservés. Les signes de ponctuation séparent les mots. Une question vague n'est pas
toujours détectée : la clarification n'est pas une garantie de fiabilité.
Le lecteur ne lit aucun autre document et ne conserve pas les questions.

Le calcul s'effectue sans modèle téléchargé, avec le noyau C local (compilateur C
nécessaire pour cette commande), un bras à la fois et au plus 512 Mio d'espace virtuel.
Les poids, les prédictions compressées et `report.json` restent dans le répertoire
indiqué. Un répertoire existant est refusé pour préserver les preuves.

## Choix d'architecture et de mesure

![Source, copie et clarification](lecture-contrastive/lecteur.svg)

[Diagramme éditable](lecture-contrastive/lecteur.drawio) · [Protocole prospectif](lecture-contrastive/protocole.md)
· [Lecteur](../../genesis/lm/contrast_reader.py) · [Comparaison](../../tools/contrast_reading.py)
· [Tests](../../tests/test_contrast_reading.py).

Le même TinyGPT traite chaque passage. Il reçoit des indices d'égalité entre mots,
pas un dictionnaire de métiers ou les réponses attendues. La tête source juge si la
question désigne ce passage ; la tête de copie classe ses positions. Les scores « copie
avec source donnée » servent seulement à diagnostiquer les erreurs. Deux questions sur
une scène comptent comme **une** réussite si les deux sources et les deux mots sont exacts.
La règle qui rend une clarification quand il n'existe pas exactement un passage accepté,
et sa formulation française, sont programmées, pas apprises.

Les poids sont entraînés depuis une initialisation commune, pas repris du GPT historique.
Le témoin bénéficie lui aussi du nouvel encodage, des deux têtes et des mêmes exemples.
Le contraste porte sur l'entraînement, **pas** sur une comparaison à architecture égale
avec le GPT génératif du chat. Si deux consignes ont les mêmes motifs de recouvrement,
le modèle peut les confondre : il n'a pas accès au sens lexical de mots jamais partagés.
Les nouveaux noms et valeurs sont des étiquettes fictives ; réussir ces gabarits ne
qualifie pas des horaires ou des dossiers réels.

## Journal de LC-01

1. Gel interne du [protocole](lecture-contrastive/protocole.md), SHA-256
   `52cfbf3693cd6cd49339c122a85b01d1f84fc4736faed85dfd38a124b31d9433`.
   Les fichiers `heritage-{train,valid}.jsonl` proviennent uniquement des partitions
   homonymes couleur/forme de `genesis.lm.curriculum._examples`. Les drapeaux `previous_correct`
   sont ceux de la troisième étape du rapport historique reproduit (SHA-256
   `b7bd942c53ddf76439f1adfb82f9c90800977f7d478e569374f626757511b503`).
2. Implémentation puis contrôles de la dérivée de classement, des poids relus et
   du barème avant mesure. Exécution de la commande ci-dessus ; ouverture de la réserve
   seulement après sauvegarde des deux bras. [Rapport brut](lecture-contrastive/report.json),
   SHA-256 `33f2e3b453502898116ba25f7f4772bd666506e6faac98c86a4f7db1c6644292`.
   Il contient les empreintes des sources, des entrées, des poids et des trois traces :
   [initiale](lecture-contrastive/initial.jsonl.gz), [témoin](lecture-contrastive/independent.jsonl.gz),
   [contrastive](lecture-contrastive/paired.jsonl.gz).

| Mesure (le dénominateur est commun aux trois bras) | Initial | Questions mélangées | Consignes opposées |
|---|---:|---:|---:|
| Scènes avec les deux bonnes réponses et sources / 100 | 0 | 64 | 52 |
| Source exacte / 200 questions précises | 12 | 176 | 128 |
| Mot exact **avec source donnée** / 200 | 16 | 188 | 200 |
| Réponse et source exactes **de bout en bout** / 200 | 0 | 164 | 128 |
| Fausses clarifications / 200 demandes précises | 176 | 12 | 72 |
| Clarifications / 100 demandes ambiguës | 76 | 100 | 100 |
| Réponses précédemment correctes conservées / 18 | 0 | 18 | 18 |

**Décision : seuil de 80 paires non atteint ; aucun gain contrastif, aucune activation.**
Le candidat copie mieux *si on lui indique le passage*, mais refuse trop souvent une
demande pourtant précise. L'ordre des deux passages inversé donne les mêmes scores de
paires. En exécution locale : 35 248 Kio de RSS maximal et 9,24 s pour la comparaison.
Après rechargement du candidat, l'exemple interactif ci-dessus a rendu `azur` pour Sam,
`ocre` pour Lina et la clarification pour la consigne sans cible. Ces trois réponses ne
remplacent pas la mesure sur les 100 scènes.
