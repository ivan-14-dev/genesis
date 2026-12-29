# LC-01 — apprendre à changer de cible quand la consigne change

Ce lecteur neuronal local répond par **un mot présent dans le passage sélectionné** ou
demande une précision. L'utilisateur fournit la question et un ou deux passages. Ni la
source ni la réponse ne sont données au modèle à l'essai. Ce n'est pas un générateur de
résumés, de code ou de prose ; il ne remplace pas le moteur du chat.

## Essayer dans le dépôt

**Essai immédiat, sans entraînement ni clé administrateur**, depuis la racine du dépôt :

```sh
python3 -m genesis.lm.anchor_reader --model docs/science/lecture-contrastive/lc02/reader \
  --passage "Le badge de Lina porte le code ocre." --passage "Le badge de Sam porte le code azur." \
  --question "Quel code porte le badge de Sam ?"
```

Le résultat est `{"source": 1, "answer": "azur", "clarify": false}`. Remplacer `Sam`
par `Lina` donne `ocre`. Sans nom (`Quel est le code du badge ?`), le lecteur demande
une précision. Le [manifeste](lecture-contrastive/lc02/reader/reader.json) lie les deux
petits fichiers de poids par empreinte. Ce paquet de recherche n'est pas installé dans
le registre du chat ; les empreintes n'équivalent pas à une signature administrative.

### Reproduire les entraînements

Depuis la racine du dépôt sous Linux, choisir un **nouveau** dossier pour les poids :

```sh
GENESIS_NN_THREADS=1 GENESIS_NN_BACKEND=c timeout 300s \
  python3 -m tools.contrast_reading --out runs/lecture-contrastive-lc01
python3 -m genesis.lm.contrast_reader --weights runs/lecture-contrastive-lc01/paired.gnnw \
  --passage "Le badge de Lina porte le code ocre." \
  --passage "Le badge de Sam porte le code azur." \
  --question "Quel code porte le badge de Sam ?"
GENESIS_NN_THREADS=1 GENESIS_NN_BACKEND=c timeout 120s \
  python3 -m tools.target_reading --parent runs/lecture-contrastive-lc01 --out runs/lecture-cible-lc02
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

## LC-02 : mesurer la correction de sélection

Le [second protocole](lecture-contrastive/protocole-cible.md) a été fixé **après** LC-01,
avant la nouvelle réserve. Le candidat ne réentraîne pas la copie. Il apprend à repérer
les mots qui changent entre deux questions d'entraînement ; lors de l'utilisation il
ne voit qu'une question. Le [lecteur](../../genesis/lm/anchor_reader.py) lie les mots
désignés aux passages par égalité, ou demande une précision faute de passage unique.
Il n'apprend pas une grammaire générale du français.

**Diagnostic supplémentaire prévu après gel** : rejouer aussi la validation d'origine des
47 scènes à deux objets sur les poids historiques et LC-02 inchangés. Pour le lecteur
extractif, séparer les deux phrases sources par leur ponctuation et ignorer seulement
le point final de la réponse ; le GPT historique reste génératif. Ne pas utiliser ce
rejeu connu pour changer les poids, le seuil, ou le résultat primaire LC-02.

![Désignation de la cible et réemploi du lecteur de mots](lecture-contrastive/lecteur-cible.svg)

**Journal d'exécution.** Protocole gelé (`f0ba907d33d5ae8d727e635f6e2eab6e02f70f6de245cca06e5f20d108f6d66a`).
Implémentation et contrôles sur mots cibles, absence d'oracle et poids remplacés ;
entraînement du MLP de 82 paramètres, sauvegarde puis relecture avant la mesure.
[Rapport LC-02](lecture-contrastive/lc02/report.json), SHA-256
`a8a653495cb5f337da04e02ff3f74905b93264285a10dcbe9f3e764acb6bd5b7` ;
[prédictions de tous les bras](lecture-contrastive/lc02/predictions.jsonl.gz),
SHA-256 `0fb781a8f52ea85e8c692a7e52138ab2b952c66935d6fa305c847fb4c90fa6b3`.
Le [script de notation](../../tools/target_reading.py) utilise le même barème que LC-01.
Le code exact du premier essai, avant ce partage de barème, est dans le commit `7d173e3`.
Les sources LC-02 mesurées sont dans `7bb3c90`. Après gel, le lanceur LC-01 a été
corrigé pour refuser une plateforme non Linux avant d'importer `resource` ; aucune
modification des poids, du barème ou des résultats.

| Nouvelle réserve LC-02 | LC-01 mélangé | LC-01 contrastif | Contrôle « mot rare » | LC-02 neuronal |
|---|---:|---:|---:|---:|
| Scènes avec les deux bonnes réponses et sources / 100 | 64 | 59 | 76 | **76** |
| Sources exactes / 200 | 176 | 130 | 188 | **188** |
| Copies exactes avec source donnée / 200 | 176 | 176 | 176 | 176 |
| Réponses et sources exactes, de bout en bout / 200 | 164 | 130 | 176 | 176 |
| Clarifications / 100 consignes ambiguës | 91 | 83 | 96 | **96** |
| Réponses précédemment correctes conservées / 18 | 18 | 18 | 18 | **18** |
| Paires exactes si la question demande d'ignorer un distracteur / 100 | 0 | 0 | 0 | **0** |

LC-02 réussit 50/50 paires « bibliothèque » et 26/50 paires « atelier ». L'inversion
des passages ne change pas le total. La tête améliore la sélection par rapport aux lecteurs
LC-01, mais **ne dépasse pas le contrôle lexical**. Avec 76/100, le critère préannoncé
de 80 n'est pas atteint. Le cas où il faut ignorer un mot montre une limite : repérer
un mot partagé n'est pas comprendre une négation. Pic de RSS LC-02 : 34 084 Kio ;
aucun processus d'entraînement permanent et aucune activation.

**Retour au symptôme d'origine, hors critère primaire.** Les [deux prédictions pour chaque
scène](lecture-contrastive/lc02/reference.json) donnent **0/47** paires au TinyGPT
génératif historique et **47/47** au lecteur extractif LC-02. Le JSON brut a pour
SHA-256 `77d85b3d1e7d18f2299ab907c037b8f664a2a39dc80ff6591bbed94470b4b09e` et relie
l'empreinte des poids historiques à celle de la population de validation. Même contenu,
mais formats différents : on ne peut pas attribuer le gain à la seule perte contrastive.
Le lecteur résout ce problème de référence, **pas** la compréhension générale des consignes.
Ne pas réentraîner sur ces échecs puis présenter le même lot comme un nouveau test.

[R-01 — essai sans réentraînement sur des chaînes de faits, des exceptions, des preuves et des suites numériques](RAISONNEMENT-R01.md).
