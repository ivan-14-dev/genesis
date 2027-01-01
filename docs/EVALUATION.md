# Évaluation sur des tests publics

Jusqu'ici, Genesis n'était mesuré que sur des mondes qu'il génère lui-même. `genesis eval` le mesure sur des
tests publics reconnus, téléchargés depuis leur source officielle, jamais utilisés pour l'entraîner ou le régler.
Chaque rapport garde la version du jeu de données, les éléments tirés, le commit de Genesis et des témoins
simples, pour qu'un score se reproduise et se compare d'une version à l'autre.

## Utilisation

```bash
python -m genesis eval fetch                                   # OEIS (échantillon), ARC-AGI-1, bAbI, romans dans ~/.genesis/bench
python -m genesis eval run --out results/eval-AAAA-MM-JJ.json  # toutes les suites, un rapport JSON
python -m genesis eval run --suite oeis --shown 25 --out results/eval-oeis-25.json
python -m genesis eval fetch --suite babi --babi-archive ~/Téléchargements/tasks_1-20_v1-2.tar.gz
```

`fetch` a besoin de `git`. L'OEIS compte environ 400 000 fichiers : le dépôt est cloné sans contenu, puis seuls
les fichiers tirés (500 par défaut, graine 2026) sont récupérés. La liste vient de git lui-même, donc ce petit
téléchargement donne exactement le même échantillon qu'un clone complet. `run` lance chaque élément dans son
propre processus, avec une mémoire neuve et une limite de temps (`--timeout`, 60 s par défaut) : rien de ce qui est
appris sur un élément ne passe au suivant.

## Les suites

| Suite | Source | Tâche | Notation |
|---|---|---|---|
| `oeis` | [oeis/oeisdata](https://github.com/oeis/oeisdata), CC BY-SA 4.0 | Lire les 14 premiers termes un par un, prédire les 5 suivants | Les 5 termes exacts ; seuls les termes et mots-clés sont lus |
| `arc` | [fchollet/ARC-AGI](https://github.com/fchollet/ARC-AGI), Apache 2.0 | 400 tâches d'évaluation publique : déduire une grille de sortie de 2 à 5 exemples | Grille exacte, un essai |
| `babi` | tâches bAbI 1 à 20, version 1.2, anglais | Lire une histoire phrase par phrase dans le chat, répondre aux questions | Réponse structurée seulement (voir plus bas) |
| `gsm8k` | [openai/grade-school-math](https://github.com/openai/grade-school-math), MIT | 1 319 problèmes écrits en anglais, réponse en un nombre | Nombre exact ; le modèle n'apprend que sur les 7 473 problèmes d'entraînement |
| `planning` | générée à partir de graines, rien à télécharger | Atteindre un ou deux buts dans un monde causal appris (étape 7) | But atteint dans le nombre de pas permis |
| `lm` | 5 romans français du domaine public, [GITenberg](https://github.com/GITenberg) (Project Gutenberg) | Apprendre le français de zéro sur 80 % de chaque livre, prédire les 10 % finaux (étape 8) | Bits par octet de texte, plus bas = mieux |

Témoins, sur la même entrée et la même notation :

- **OEIS :** répéter le dernier terme ; prolonger la table des différences (exact pour tout polynôme de degré 4
  au plus) ; la plus petite récurrence linéaire entière d'ordre 1 à 3 qui colle à tous les termes montrés.
- **ARC :** recopier l'entrée ; une sortie constante ; remplir avec la couleur majoritaire ; la première rotation,
  symétrie ou transposition qui explique tous les exemples.
- **bAbI :** la réponse la plus fréquente de la partie entraînement de chaque tâche.

**bAbI est noté sévèrement.** Une réponse ne compte que si Genesis la donne sous forme structurée : une question
sémantique jugée « supported » vaut *yes*, « opposed » vaut *no*. Le texte de la réponse n'est jamais fouillé à la
recherche du mot attendu, pour qu'un écho de la question ne passe pas pour une réponse.

## Résultats du 25 décembre 2026

Branche `eval/01-public-bench`, posée sur `main`. Rapports complets :
[`eval-2026-12-25.json`](../results/eval-2026-12-25.json) (14 termes montrés) et
[`eval-2026-12-25-shown25.json`](../results/eval-2026-12-25-shown25.json) (25 termes montrés).

| Suite | Genesis | Meilleur témoin | Remarque |
|---|---:|---:|---|
| OEIS, 14 termes montrés | **32/410 (7,8 %)** | 24/410, récurrence linéaire | 90 suites sur 500 trop courtes ; moins de 0,5 s par suite |
| OEIS, mot-clé `easy` | **24/115 (20,9 %)** | – | |
| OEIS, 25 termes montrés | **24/305 (7,9 %)** | 11/305, récurrence linéaire | 195 suites trop courtes |
| ARC-AGI-1, évaluation | **0/400**, non pris en charge | 0/400 | Genesis n'a pas encore de module de grilles ; la symétrie résout 7/400 tâches d'entraînement |
| bAbI | non mesuré | – | Le téléchargement officiel n'était pas accessible depuis la machine de mesure |

**Ce que ces chiffres montrent.**

1. **Genesis bat les témoins sur de vraies suites, mais de peu.** Il résout 10 suites qu'aucun témoin ne résout,
   comme les puissances sixièmes `(t·t)·(t·(t·t))` ou une récurrence modulo 11, et rate 2 suites que la récurrence
   linéaire résout. 92 % des suites restent hors de portée de son langage de règles actuel (fenêtre de 3 termes,
   pas de division, pas de boucle).
2. **Il valide trop facilement sur des données réelles.** Sur ses propres mondes, il n'a jamais validé une fausse
   règle. Ici, avec 14 termes, 23 de ses 39 règles validées prédisent juste (59 %) ; avec 25 termes, 17 sur 49
   (35 %). La tolérance aux observations corrompues (une règle peut survivre jusqu'à 75 % d'erreurs si elle bat le
   hasard) laisse passer des règles fausses sur des suites qui ne sont pas bruitées. C'est le premier défaut à
   corriger, avant même d'élargir le langage.
3. **ARC et bAbI donnent le point zéro.** Les scores de ces deux suites montreront l'effet du lecteur de prose et
   du module de grilles du plan.

## Étape 2 : sources exactes et récurrences plus longues (26 décembre 2026)

Branche `eval/02-validation`, posée sur `eval/01-public-bench`. Rapports :
[`eval-2026-12-26.json`](../results/eval-2026-12-26.json) et
[`eval-2026-12-26-shown25.json`](../results/eval-2026-12-26-shown25.json).

**Ce qui a changé.**

- **Validation sur une source exacte.** Une suite tapée par une personne ou publiée n'est jamais corrompue : une
  règle qui rate un de ses termes est fausse, pas bruitée. Sur une telle source (`InductionConfig.exact_source`,
  activé pour les suites du chat et donc du banc), une règle n'est validée que si tous ses ratés tombent dans le
  premier tiers des observations, car beaucoup de suites publiées commencent par quelques termes irréguliers.
  Les règles restent proposées, notées et utilisées pour prédire comme avant.
- **Récurrences plus longues.** Sur une source exacte, le solveur linéaire voit aussi `x[t-4]` et `x[t-5]`, avec
  des coefficients jusqu'à 256 (par exemple 10ⁿ − 5ⁿ = 15·a(n−1) − 50·a(n−2)). La recherche énumérée ne change
  pas. Le choix est gardé avec l'état de chaque règle, donc il survit à un redémarrage.
- **Rien ne change pour les flux qui peuvent être corrompus.** Les mondes de `docs/RESULTS.md` gardent leurs
  réglages : la version rapide de `genesis benchmark` (graines 100 à 109) donne des résultats identiques avant et
  après, hors temps de calcul.

| Mesure (échantillon de test, graine 2026) | Avant | Après |
|---|---:|---:|
| Suites prédites, 14 termes montrés | 32/410 (7,8 %) | **37/410 (9,0 %)** |
| Suites prédites, mot-clé `easy` | 24/115 | **29/115** |
| Règles validées qui prédisent juste, 14 termes | 23/39 (59 %) | **21/22 (95 %)** |
| Suites prédites, 25 termes montrés | 24/305 | **26/305** |
| Règles validées qui prédisent juste, 25 termes | 17/49 (35 %) | **13/13 (100 %)** |
| Suites que seul un témoin résout | 2 | **0** |

Le temps reste sous 0,6 s par suite. La seule règle validée encore fausse, `2 − x[t-2]` sur A330466, colle à
tous les termes montrés : un préfixe fini ne force pas la suite.

**Méthode.** Chaque réglage a été choisi sur un échantillon de développement séparé (500 autres suites, graine 7,
aucune en commun avec le test), puis l'échantillon de test n'a servi qu'à la mesure finale. Sur le développement,
les suites prédites passent de 31/398 à 40/398, et les règles validées justes de 28/51 à 27/31.

**Essayé et écarté, sur le développement.**

| Piste | Suites prédites (développement) | Décision |
|---|---:|---|
| Validation exacte seule | 31 | gardée (précision) |
| + `x[t-4]`, `x[t-5]` pour le solveur linéaire | 37 | gardée |
| + coefficients jusqu'à 256 | **40** | gardée |
| + 5 termes linéaires au lieu de 4 | 37 | écartée |
| Retards jusqu'à `x[t-7]` au lieu de `x[t-5]` | 37 | écartée : moins d'observations utilisables |
| Conditions `si … alors … sinon` sur les suites | 31 | écartée : aucun gain, validations moins sûres |
| Somme des termes précédents comme variable | +0 (estimé hors de Genesis) | écartée |
| Division entière (formes `⌊p(n)/d⌋`, `a(n−1) + ⌊(n+c)/d⌋`) | +1 (estimé hors de Genesis) | écartée |

La division et le test de divisibilité ne sont pas ajoutés : le gain estimé est d'une suite sur 398, et un
nouvel opérateur change le manifeste inné, donc toute mémoire déjà créée refuserait de démarrer (« innate
manifest changed since birth ») sans un chemin de mise à niveau dédié. Les suites encore ratées demandent surtout
des boucles (nombres premiers, diviseurs), des chiffres (mot-clé `base`) ou la lecture de triangles (`tabl`).

## Étape 3 : le lecteur de prose (26 décembre 2026)

Branche `eval/03-reader`, posée sur `eval/02-validation`. Code : `genesis/reader.py`, démonstrations :
`genesis/reader_demos.py`.

**Ce qui a changé.**

- **Des cadres de phrase appris sur démonstrations.** Une démonstration associe une phrase à son sens
  (« Mary moved to the bathroom. » → `move(mary, bathroom)`). Les mots des arguments sont alignés et deviennent des
  emplacements : `$1 moved to the $2`. Une phrase nouvelle n'est lue que si un cadre appris la recouvre mot pour mot
  autour de ses emplacements ; sinon le lecteur s'abstient. 75 démonstrations, anglaises et quelques françaises,
  donnent 71 cadres. Un emplacement ne peut pas contenir un mot qui appartient à un cadre (« is », « not »), ce qui
  évite les lectures abusives.
- **Des opérateurs innés et déclarés** (`reader.OPERATORS`, `reader.QUESTIONS`) : où se trouve une personne ou un
  objet au fil du temps, ce qu'une personne tient, qui a donné quoi à qui, l'appartenance à une classe et ce que
  ses membres partagent, les directions et les tailles avec leurs conséquences transitives, l'ordre « hier, ce
  matin, cet après-midi, ce soir ». Ils ne contiennent aucune connaissance d'un monde particulier.
- **Dans le chat**, chaque conversation garde son histoire. Un message de plusieurs phrases qui contient une
  question est lu dans l'ordre : les affirmations sont enseignées (histoire ou mémoire sémantique), puis les
  questions reçoivent leur réponse. « Réponds en un mot » est compris comme une consigne de forme, pas comme un
  fait. Les phrases de la grammaire sémantique (« Zog is a dax ») restent à elle.

| Mesure | Avant | Après |
|---|---:|---:|
| R-01, logique en un seul message de prose (`chat/logique-libre`) | 0/6 | **6/6** (3 paires sur 3) |
| R-01, histoires en français libre dans le chat | 0/16 | 2/16 |
| bAbI, questions où Genesis donne une réponse structurée | 0 | non mesuré ici |

**Lecture honnête.**

1. **R-01 n'est pas un test à l'aveugle.** Ses cas sont publics dans le dépôt depuis le 29 novembre, et je les ai lus
   avant d'écrire le lecteur. Le gain vient d'une seule chose : séparer les prémisses de la question et respecter la
   consigne de forme. Le raisonneur, lui, n'a pas changé.
2. **Les 2 histoires réussies sont les deux cas sans réponse**, gagnés parce que le lecteur s'abstient sur tout ce
   qu'il ne sait pas lire. Les 14 autres demandent de suivre des relations inventées (« le pli de Varo contient du
   jade ») ou de calculer, ce que ses cadres ne couvrent pas. Je n'ai pas ajouté de démonstrations calquées sur ces
   phrases : ce serait apprendre le test.
3. **bAbI est le vrai test de ce lecteur**, et il reste à mesurer. Les démonstrations suivent la formulation des
   histoires bAbI telle que je la connais ; seul le jeu de test réel dira si elle est juste. La commande
   `python -m genesis eval fetch --suite babi` puis `python -m genesis eval run --suite babi --out results/babi.json`
   le mesure sur un ordinateur qui accède au site de Facebook, et `--babi-archive` accepte le fichier déjà téléchargé.
4. **Pas encore de cadres appris dans le chat.** Les démonstrations sont un fichier ; les enseigner en conversation,
   avec validation sur des phrases nouvelles comme pour `constructions.py`, est la suite logique.

Reproduire la mesure R-01 (les cas sont sur la branche `exp/common-08-portable`) :

```python
import json, os, tempfile
from genesis.agent import Genesis
from genesis.chat import ChatEngine
cases = json.load(open("docs/science/raisonnement-r01/cas.json"))
words = {"supported": "oui", "opposed": "non", "unknown": "indéterminé", "conflict": "contradictoire"}
ok = 0
for fam in cases["logic"]:
    for premises, verdict, _ in fam["cases"]:
        agent = Genesis(os.path.join(tempfile.mkdtemp(), "m.db"))
        chat = ChatEngine(agent)
        cid = chat.new_conversation()["id"]
        prompt = ("Voici les faits. " + ". ".join(premises) + ". " + fam["question"]
                  + " Réponds en un mot : oui, non, indéterminé ou contradictoire.")
        ok += chat.send(cid, prompt)["reply"]["text"] == words[verdict]
        agent.close()
print(ok, "/ 6")
```

## Étape 4 : la famille Genesis et son chef d'orchestre (26 décembre 2026)

Branche `eval/04-family`, posée sur `eval/03-reader`. Code : `genesis/family.py`.

- **Sept modules versionnés** : `induction` 1.1.0, `logic` 1.0.0, `reader` 1.0.0, `vision` 1.0.0, `grounding`
  1.0.0, `language` 1.0.0 et `grids` 0.0.0 (pas encore construit). Chacun a un rôle, ses fichiers sources et ses
  tests publics.
- **Jamais de changement silencieux.** La mémoire garde la version et l'empreinte du code de chaque module ; au
  réveil, un module modifié est inscrit dans `family_history` avec la session où il est arrivé, comme les manifestes
  innés.
- **Le chef d'orchestre nomme le module de chaque réponse** (`meta["module"]`, par exemple `reader 1.0.0`). Il
  combine déjà deux modules dans un même message : le lecteur pour l'histoire, la logique pour les classes.
- **Une porte contre les régressions.** `python -m genesis family` affiche les modules, leur version et leur
  dernier score public ; `python -m genesis family --compare AVANT.json APRÈS.json` sort en erreur si le score
  d'un module baisse. Chaque rapport d'évaluation note désormais la version de chaque module.

Mesure : aucun changement de score attendu, et aucun constaté. OEIS 37/410 et ARC 0/400, identiques à l'étape 2
([`eval-2026-12-26-family.json`](../results/eval-2026-12-26-family.json)) ; `--compare` ne signale aucune
régression ; 330 tests passent, avec le même échec préexistant sur le test de connexion.

## Étape 5 : recherche plus profonde (26 décembre 2026) — essayée, rien gardé

Sur l'échantillon de développement de l'OEIS, chercher plus loin n'aide pas : énumérer jusqu'à 7 nœuds au lieu de 5
fait tomber les suites prédites de 40 à 22 (plus de règles fausses qui collent aux premiers termes), approfondir
jusqu'à 11 nœuds ou commencer les recherches profondes plus tôt les laisse à 40, pour un temps de calcul jusqu'à
5 fois plus long. Ce qui manque aux suites ratées est un langage plus riche (boucles, chiffres, triangles,
polynômes à coefficients fractionnaires), pas une recherche plus longue. Aucun code n'a été gardé.

## Étape 6 : le module de grilles (26 décembre 2026)

Branche `eval/06-grids`, posée sur `eval/04-family`. Code : `genesis/grids.py`. Rapport :
[`eval-2026-12-26-grids.json`](../results/eval-2026-12-26-grids.json).

Genesis cherche, comme pour les suites, un programme composé d'opérations de grille innées et déclarées
(`grids.OPERATIONS` : symétries, recadrage, objets, agrandissement, pavage, miroir, gravité, trous remplis, moitiés
combinées case par case, symétrisation, masques d'une couleur, recoloriage ajusté). Les paramètres (couleur de
remplissage, facteur d'échelle, table des couleurs) sont ajustés sur les exemples de la tâche ; un programme n'est
gardé que s'il reproduit **tous** les exemples, du plus court au plus long, et Genesis donne au plus trois réponses
par grille de test, comme le permet le règlement d'ARC. Sans programme qui colle, il ne répond pas.

| ARC-AGI-1 | Avant | Après |
|---|---:|---:|
| 400 tâches d'évaluation publique, tâches résolues | 0 | **24 (6,0 %)** |
| Tâches où Genesis répond | 0 | 25, dont **24 justes** |
| 400 tâches d'entraînement, tâches résolues | 0 | 56 (14 %) |

**Méthode.** Les opérations ont été choisies en regardant seulement les tâches d'entraînement (45, puis 48, puis
56 résolues sur 400), puis l'évaluation a été lancée une seule fois. Environ 1,3 s par tâche sur un cœur.

**Lecture honnête.** 6 % reste loin de l'état de l'art sur ARC-AGI-1. De mémoire, les meilleures recherches de
programmes du concours de 2020 dépassaient 20 % sur les tâches cachées, et les meilleurs systèmes récents vont
bien au-delà. Le point fort est la prudence : quand Genesis répond, il a raison 24 fois sur 25, parce qu'un
programme doit expliquer tous les exemples. La suite logique est un langage de grilles plus riche (objets déplacés,
lignes tracées, comptages) et des programmes plus longs, avec la même règle de validation.

## Étape 7 : la planification difficile (26 décembre 2026)

Branche `eval/07-planning`, posée sur `eval/06-grids`. Code : `genesis/planner.py` (nouveau module `planning` de la
famille) et `genesis/bench/planning.py` (`python -m genesis eval run --suite planning`). Rapport :
[`eval-2026-12-26-planning.json`](../results/eval-2026-12-26-planning.json).

**Pourquoi un nouveau test.** Le test de planification interne posait des buts à 2 à 4 actions au hasard avec 8 pas
permis : un agent qui agit au hasard en atteignait déjà la plupart. Ici, chaque but est choisi par une recherche sur
la vraie physique du monde (côté banc, jamais vue par Genesis) : il est atteignable pour la première fois en
exactement 3 à 8 actions, et Genesis a ce nombre plus 2 pas. Trois mondes : 4 propriétés et 4 actions, 6 et 6, et
6 et 6 avec 10 % de bruit sur les résultats. Les buts sont seuls ou à deux en même temps. Genesis apprend chaque
monde comme d'habitude (60 observations, 120 expériences), puis planifie. Graines 0 à 4 ; les graines 10 à 14 ont
servi aux essais.

**Ce qui a changé.** La recherche reste limitée à 6 actions imaginées par la politique de sécurité, qui n'a pas
bougé. Mais quand aucun plan n'atteint le but dans cette limite, Genesis marche vers l'état imaginé le plus proche
du but (moins de buts manqués, puis valeurs les plus proches) et replanifie de là. Et un but peut maintenant être
une liste de conditions qui doivent toutes tenir en même temps.

| Buts atteints | Avant | Après | Au hasard | Vraie physique |
|---|---:|---:|---:|---:|
| 4×4, un but | 48/72 | **71/72** | 1/72 | 72/72 |
| 6×6, un but | 60/90 | **90/90** | 1/90 | 90/90 |
| 6×6 avec bruit, un but | 43/90 | **62/90** | 2/90 | 68/90 |
| 4×4, deux buts | impossible | **74/78** | 3/78 | 78/78 |
| 6×6, deux buts | impossible | **87/90** | 0/90 | 90/90 |
| 6×6 avec bruit, deux buts | impossible | **59/90** | 0/90 | 70/90 |
| **Total** | 151/252 (un but) | **443/510** | 7/510 | 468/510 |

Avant, tous les buts seuls à 7 ou 8 actions étaient ratés (0 sur 54 sans bruit), parce qu'ils dépassent la limite
de 6. Ils sont maintenant atteints 53 fois sur 54, et 48 fois sur 54 quand il y a deux buts. « Vraie physique » est un planificateur qui connaît les
règles cachées : c'est le plafond. Avec du bruit, il rate aussi, parce que le monde ne fait pas toujours ce qu'on
attend ; sur les graines d'essai, Genesis l'égale déjà (128 contre 127 sur 180), donc il reste peu à gagner là.

**Ce qui n'a pas bougé.** L'ancien test interne donne les mêmes résultats au cas près (99,5 % des buts sur 10
graines). OEIS et ARC sont inchangés, et `genesis family --compare` ne signale aucune régression. Environ 0,2 s de
calcul par but.

**Lecture honnête.** Ces mondes sont petits et générés. Le résultat montre que Genesis sait enchaîner des actions
apprises vers un objectif lointain ou double, pas qu'il planifie dans le monde réel.

## Étape 8 : un modèle de langage français, appris de zéro sur processeur (26 décembre 2026)

Branche `eval/08-language`, posée sur `eval/07-planning`. Code : `genesis/bench/lm.py`
(`python -m genesis eval fetch --suite lm`, puis `python -m genesis eval run --suite lm`). Rapport :
[`eval-2026-12-26-language.json`](../results/eval-2026-12-26-language.json).

**Corpus.** Cinq romans français du domaine public : *Les Misérables, tome I* (Hugo), *Germinal* (Zola),
*Madame Bovary* (Flaubert), *Le Comte de Monte-Cristo, tome I* (Dumas) et *Vingt mille lieues sous les mers*
(Verne), pris sur le miroir GitHub du Project Gutenberg. Seul le texte entre les lignes `*** START` et `*** END` est
gardé : la licence et la marque Project Gutenberg sont retirées. Chaque livre est coupé en paragraphes, dans
l'ordre : 80 % pour apprendre (3,2 Mo), 10 % pour choisir les réglages, 10 % pour la mesure finale (381 Ko), lue
une seule fois.

**Ce qui est mesuré.** Les bits par octet de texte sur la partie finale : combien de bits il faut en moyenne pour
coder chaque octet du texte qu'aucun modèle n'a vu. Plus bas est mieux. Tous les modèles sont ceux de Genesis,
entraînés ici de zéro : le découpeur BPE, le modèle n-gramme et le Transformer `TinyGPT` du moteur `genesis.nn`.
Rien n'est préentraîné, aucune bibliothèque d'apprentissage extérieure n'est utilisée.

| Bits par octet (plus bas = mieux) | Réglages d'origine | Réglages de l'étape 8 |
|---|---:|---:|
| Transformer `TinyGPT` | 2,862 | **1,677** |
| Modèle n-gramme | 1,683 | 1,647 |
| Les deux mélangés, mot à mot | — | **1,561** |
| Repères : zlib niveau 9 / modèle unigramme | 2,973 / 2,972 | |

- **Transformer d'origine :** 168 000 paramètres, 300 pas d'apprentissage (14 s). Il n'avait presque rien appris.
- **Transformer de l'étape 8 :** 1,07 million de paramètres (128 dimensions, 4 couches, 4 têtes, contexte de 128
  jetons, vocabulaire de 2 000), 4 000 pas de 8 fenêtres, soit environ 4 millions de jetons lus. 32 minutes sur
  4 cœurs, sans processeur graphique.
- **n-gramme :** ordre 5 au lieu de 3.
- **Mélange :** à chaque jeton, la probabilité donnée est la moyenne pondérée de celles des deux modèles, qui
  partagent le même découpeur. Le poids (0,5) a été choisi sur la partie réglages. Le mélange bat chacun des deux
  parce qu'ils se trompent différemment : le n-gramme retient les tournures exactes, le Transformer généralise.

Après « Le lendemain matin, », le Transformer d'origine écrivait « que les tures et de la valu. Dun il qui de les
hincdrer ». Celui de l'étape 8 écrit « sur les oreilles de son mutilité, et qui se plaignaient du premier
d'énorme.« Monsieur Aronnax, répéta le malheureux. » : des mots presque tous français, une ponctuation de
dialogue, un personnage de Verne, mais pas encore de sens.

**Méthode.** Réglages essayés sur la partie réglages seulement : n-gramme d'ordre 2 à 5 et vocabulaire de 1 000 à
4 000 ; Transformer à 1 500 pas (1,927) puis 4 000 pas (1,671) ; poids du mélange de 0,1 à 0,9. La mesure finale a
été lancée une fois. Les résultats du moteur ne dépendent pas du nombre de cœurs : plus de cœurs vont seulement
plus vite. OEIS, ARC et la planification sont inchangés, et `genesis family --compare` ne signale aucune régression.

**Lecture honnête.** C'est un petit modèle sur 3 Mo de romans : il ne comprend pas ce qu'il écrit et ne sait pas
répondre à une question. La courbe montre qu'il apprend encore (1,93 à 1 500 pas, 1,67 à 4 000), donc des heures
d'apprentissage et plus de textes libres le feraient progresser, sur processeur ou sur un processeur graphique loué.
Le moteur passe 45 % de son temps dans les produits de matrices en nombres à double précision : passer en simple
précision ou élargir le bloc de calcul pour l'AVX-512 accélérerait l'apprentissage, au prix d'un travail de fond sur
les noyaux C. Le banc entraîne ses modèles hors de la mémoire. Pour s'en servir dans le chat, les textes doivent d'abord entrer
dans le corpus approuvé, en UTF-8 (`genesis corpus add`, puis `genesis corpus approve`), puis le modèle s'entraîne
avec les mêmes réglages : `genesis lm train --kind gpt --dim 128 --n-layers 4 --n-heads 4 --block-size 128
--vocab-size 2000 --steps 4000 --batch-size 8`.

## Étape 9 : plus de romans et un entraînement plus long (27 décembre 2026)

Branche `eval/09-language-more`, posée sur `main` après la PR #28. Rapport :
[`eval-2026-12-27-language-more.json`](../results/eval-2026-12-27-language-more.json).

Quatorze romans français du domaine public s'ajoutent, pour l'apprentissage seulement : les tomes II à V des
*Misérables*, les tomes II à IV du *Comte de Monte-Cristo*, *Les Trois Mousquetaires*, *Le Rouge et le Noir*,
*L'Assommoir*, *Nana*, *Au Bonheur des Dames*, *Le Tour du monde en quatre-vingts jours* et *Voyage au centre de la
Terre*. Les parties réglages et test restent celles des cinq livres de l'étape 8, donc les scores se comparent. Les
modèles « après » lisent 13,6 Mo au lieu de 3,2. Une ligne de fin du Project Gutenberg, restée dans certains
livres, est maintenant retirée : la partie test change de 102 octets sur 381 Ko.

| Bits par octet (plus bas = mieux) | Réglages d'origine | Étape 8 | Étape 9 |
|---|---:|---:|---:|
| Transformer `TinyGPT` | 2,877 | 1,677 | **1,521** |
| Modèle n-gramme d'ordre 5 | 1,681 (ordre 3) | 1,647 | **1,527** |
| Les deux mélangés, mot à mot | — | 1,561 | **1,435** |
| Repères : zlib / unigramme | 2,971 / 2,970 | | |

Le Transformer garde sa taille (1,07 million de paramètres) et passe de 4 000 à 12 000 pas, soit 12 millions de
jetons lus, environ trois passages sur le corpus. 75 minutes sur 4 cœurs, sans processeur graphique. Sur la partie
réglages, il descendait encore à la fin : 1,91 à 2 000 pas, 1,74 à 4 000, 1,64 à 6 000, 1,57 à 8 000, 1,53 à 10 000,
1,51 à 12 000. Le poids du mélange choisi sur la partie réglages reste 0,5.

Après « Le lendemain matin, », il écrit maintenant : « comme elle ne le suivait pas. C'était un geste de modeste
nerveux; mais elle ne s'était plus simple que de cette clairière, elle avait ». Les phrases sont françaises de bout
en bout, avec des accords justes, mais le sens reste flou.

**Lecture honnête.** Le gain vient surtout des données : le n-gramme, qui ne fait que compter, gagne autant que le
Transformer. Pour aller plus loin il faut à la fois plus de textes libres et un modèle plus grand, donc beaucoup plus
de calcul : c'est là que l'accélération du moteur compte.

## Étape 10 : un moteur neuronal plus rapide, au bit près (27 décembre 2026)

Branche `eval/10-nn-speed`, posée sur `main` après la PR #28. Code : `genesis/nn/_kernels.c` et
`genesis/nn/backend.py`.

- **Noyau AVX-512 :** le produit de matrices a un micro-noyau 8 lignes × 8 colonnes en vecteurs de 8 nombres, choisi
  quand le processeur le permet. Les noyaux AVX, 2 voies et scalaire traitent les mêmes tuiles par groupes de
  4 lignes.
- **Cœurs :** le moteur utilise par défaut jusqu'à 4 cœurs au lieu de 2 (`GENESIS_NN_THREADS` le change toujours).

Chaque élément d'un produit est toujours calculé par la même suite d'opérations, dans le même ordre : les poids
appris sont identiques au bit près à ceux de l'ancien moteur, quel que soit le noyau ou le nombre de cœurs. Le test
du moteur le vérifie pour les quatre noyaux et 1 à 4 cœurs, et 40 pas d'apprentissage du Transformer de l'étape 9
donnent la même empreinte de poids avec l'ancien et le nouveau moteur.

| Transformer de l'étape 9 (1,07 million de paramètres), 4 cœurs | Avant | Après |
|---|---:|---:|
| Secondes par pas de 8 fenêtres de 128 jetons (médiane de 5 mesures) | 0,377 | **0,328** |
| Jetons appris par seconde | 2 700 | **3 100** |

**Lecture honnête.** Le gain est de 13 % seulement. Un seul cœur atteint déjà environ 38 milliards d'opérations
par seconde sur les grands produits, près du maximum de ce processeur sans multiplication-addition fusionnée. Le
reste vient du partage entre cœurs : sur cette machine, quatre calculs en parallèle ne vont que 2,4 fois plus vite
qu'un seul. Les deux vrais leviers restants changeraient les résultats au bit près : la multiplication-addition
fusionnée et le calcul en simple précision, qui pourraient chacun presque doubler la vitesse.

## Étape 11 : des règles locales apprises sur les grilles (27 décembre 2026)

Branche `eval/11-grids-more`, posée sur `main` après la PR #30. Code : `genesis/grid_rules.py` (module `grids`
1.1.0). Rapport : [`eval-2026-12-27-grid-rules.json`](../results/eval-2026-12-27-grid-rules.json).

Beaucoup de tâches ARC gardent la taille de la grille et changent des cases selon ce qui les entoure. Genesis
décrit maintenant chaque case par une *vue* innée, de la plus simple à la plus riche : sa couleur seule, ses
4 ou 8 voisines (vues telles quelles ou par nature : bord, fond, même couleur, autre couleur), la première couleur
rencontrée dans chaque direction, sa place entre deux couleurs égales, la taille de son objet et son rang, le
nombre de voisines colorées. Pour chaque vue, il apprend sur les exemples seuls une table « ce que la case voit →
la couleur qu'elle prend ». Une vue n'est gardée que si sa table ne se contredit sur aucune case d'aucun exemple,
et elle ne répond que si chaque case du test montre quelque chose que les exemples ont déjà appris. Quand une vue
riche n'a jamais vu une case, la vue cohérente la plus simple qui l'a vue décide, comme le repli d'un modèle de
langage.

| ARC-AGI-1 | Étape 6 | Étape 11 |
|---|---:|---:|
| 400 tâches d'entraînement, résolues | 56 | 76 (76 justes sur 79 réponses) |
| 400 tâches d'évaluation, résolues | 24 | **28** (28 justes sur 29 réponses) |

**Méthode.** Les vues ont été choisies sur les tâches d'entraînement seulement ; l'évaluation a été lancée une
fois. Deux essais n'ont rien apporté et ont été retirés : des vues sur la forme et le bord des objets (aucune tâche
de plus), et des règles locales appliquées après un premier programme (une tâche de plus, mais quatre réponses
fausses).

**Lecture honnête.** Le gain est réel mais petit, et il est plus faible sur l'évaluation, plus difficile, que sur
l'entraînement. Parmi les tâches d'entraînement ratées de même taille, 155 n'ont aucune vue cohérente : elles
demandent de déplacer, copier ou compter des objets, ce qu'une règle case par case ne sait pas faire. Genesis reste
prudent : il ne se trompe qu'une fois sur 29 réponses.

## Étape 12 : l'analyste de suites (27 décembre 2026)

Branche `eval/12-sequences`, posée sur `main` après la PR #30. Code : `genesis/sequences.py` (module `induction`
1.2.0), branché dans le chat et dans le banc OEIS. Rapport :
[`eval-2026-12-27-sequences.json`](../results/eval-2026-12-27-sequences.json).

L'apprenant de règles lit une suite terme par terme, comme l'agent rencontre n'importe quel monde. Quand il n'a
pas validé de règle, l'analyste regarde maintenant toute la suite d'un coup et essaie quelques familles innées,
déclarées dans `sequences.FAMILIES`, de la plus simple à la plus riche : suites périodiques (après un ou deux
termes à part), polynômes en n, récurrences linéaires, récurrences dont les coefficients dépendent de n (nombres
de Catalan, factorielles, coefficients binomiaux), suites entrelacées, fonctions classiques de n (nombres
premiers, diviseurs, chiffres), différences et sommes partielles, triangles lus par lignes. Tout le calcul est
exact, en fractions. Une hypothèse n'est gardée que si elle explique **tous** les termes montrés avec au moins
4 termes de plus que de paramètres ajustés. Sinon l'analyste ne dit rien. Dans le chat, sa réponse est présentée
comme une hypothèse, pas comme une connaissance validée.

| OEIS, 410 suites (5 termes exacts après 14) | Étape 2 | Étape 12 |
|---|---:|---:|
| Suites prédites | 37 | **50** |
| dont marquées « faciles » (115) | 24 | 38 |
| Réponses de l'analyste justes | — | 22 sur 25 |
| Témoin : meilleure récurrence linéaire simple | 24 | 24 |

**Méthode.** Les familles ont été choisies sur l'échantillon de développement de 398 suites (graine 7, distinct
de l'échantillon de test) : 40 suites prédites avant, 49 avec les premières familles, 53 avec les triangles et les
périodes à pré-période. Le test a été lancé une fois.

**Lecture honnête.** Genesis prédit maintenant une suite sur huit, contre une sur onze. Les suites ratées sont
surtout des développements de fractions rationnelles longues, des suites de chiffres, des fractions continues et
des suites définies par une propriété (« nombres premiers p tels que… ») : elles demandent des familles plus riches
ou plus de termes.

## Étape 13 : réutiliser d'une tâche à l'autre (27 décembre 2026) — essayée, rien gardé

Idée : garder les programmes de grilles qui ont résolu des tâches et les essayer en premier sur les tâches
suivantes, comme une bibliothèque qui grandit. Mesure sur ARC : bibliothèque apprise sur 200 tâches
d'entraînement, essayée sur les 200 autres. Résultat : 37 tâches sur 200 avec ou sans bibliothèque. Les
programmes qui marchent sont déjà courts, et la recherche les trouve sans aide. Aucun code n'a été gardé. Ce qui
manque est un vocabulaire plus riche, ce que fait l'étape 15.

## Étape 14 : Genesis utilisable partout (27 décembre 2026)

Pas de changement de score : cette étape rend Genesis utilisable sur un serveur, un petit appareil ou derrière un
chatbot. Détails et exemples dans [`INTEGRATION.md`](INTEGRATION.md). 354 tests passent après fusion (PR #33).

## Étape 15 : objets, lignes, motifs et blocs sur les grilles (27 décembre 2026)

Branche `eval/15-objects`, posée sur `main` après la PR #33. Code : `genesis/grid_objects.py` (module `grids`
1.2.0), branché dans `grids._candidates`. Rapport :
[`eval-2026-12-27-grid-objects.json`](../results/eval-2026-12-27-grid-objects.json).

**Pourquoi.** Après l'étape 11, les tâches d'entraînement ratées se rangeaient ainsi : 118 de même taille où la
sortie **ajoute** des cases (lignes, motifs à compléter), 52 où elle mélange ajout et retrait, 25 de recoloriage,
16 où des objets **bougent**, 102 où la sortie change de taille (un bloc à extraire, une petite réponse). Les
règles case par case ne voient pas les objets entiers.

**Ce qui a changé.** De nouvelles opérations innées, déclarées dans `grid_objects.OPERATIONS`, dont les
paramètres (une direction, une couleur, un pas, une couleur d'ancre) sont ajustés sur les exemples par la même
recherche que les autres programmes, et gardées seulement si elles reproduisent **tous** les exemples :

- **Objets qui bougent** : glisser d'un seul bloc jusqu'au bord ou à un autre objet ; tout décaler d'un même pas ;
  une couleur qui se décale ; des objets qui avancent vers un objet d'ancre jusqu'à le toucher, ou qui s'alignent
  sur son bord.
- **Objets choisis ou comptés** : l'objet qui se distingue (forme unique, couleur unique, le plus grand, le plus
  petit, le plus de couleurs) ; une rangée aussi longue que le nombre d'objets ; une copie de plus dans une
  direction.
- **Lignes** : des rayons tirés depuis chaque case d'une couleur, dans les directions apprises **pour cette
  couleur** (une couleur trace à l'horizontale, une autre à la verticale), avec une couleur au croisement si les
  exemples en montrent une ; deux cases de même couleur face à face reliées par une ligne.
- **Motifs à compléter** : une grille qui se répète (par lignes et colonnes, ou le long des diagonales) retrouve
  ses cases manquantes, avec la plus petite période qui s'accorde à toutes les cases connues.
- **Grilles en blocs** : une grille coupée par des lignes pleines donne le bloc qui se distingue, ou une grille
  d'une case par bloc.
- **Petites réponses** : une couleur choisie dans l'entrée (la plus fréquente, la plus rare, celle du plus grand
  objet), ou une classe lue dans une table apprise sur les exemples (forme, symétrie, nombre d'objets…). Une table
  où chaque exemple est sa propre classe n'a rien appris : elle est refusée tant qu'aucune classe n'est vue deux fois.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 11 | Étape 15 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 28 | **36 (9,0 %)** |
| Tâches où Genesis répond | 29, dont 28 justes | 39, dont **36 justes** |
| 400 tâches d'entraînement | 76 | 99 |

**Méthode.** Les opérations ont été ajoutées une famille à la fois en regardant seulement les tâches
d'entraînement : 76, puis 77 (objets), 88 (lignes et motifs), 92 (mouvements vers une ancre), 94 (blocs), 99
(petites réponses). La première version des tables de classes donnait 13 réponses fausses sur 112 à
l'entraînement ; la règle « une classe vue deux fois » les a ramenées à 5 sur 104. L'évaluation a été lancée une
seule fois, à la fin.

**Lecture honnête.** Genesis résout maintenant une tâche d'évaluation sur onze, au lieu d'une sur quatorze, et
reste prudent : 3 réponses fausses sur 39. C'est encore loin des meilleurs systèmes sur ARC-AGI-1. Les tâches
ratées demandent surtout de combiner plusieurs de ces opérations, ou des notions qui manquent encore (compter puis
dessiner, symétrie d'un objet par rapport à un autre, objets qui se réparent).

## Étape 16 : des règles lues par rôles, sans nommer les couleurs (28 décembre 2026)

Branche `eval/16-compose`, posée sur `main` après la PR #34. Code : `genesis/grid_rules.py` (module `grids`
1.3.0). Rapport : [`eval-2026-12-28-grid-roles.json`](../results/eval-2026-12-28-grid-roles.json).

**Premier essai, écarté : enchaîner deux opérations.** Quand aucun programme d'un pas n'explique les exemples,
Genesis essayait un premier pas qui donne la bonne taille, puis un second pas ajusté sur ce que le premier
produit. Sur les 301 tâches d'entraînement ratées : aucun enchaînement trouvé avec 24 premiers pas ; avec 400,
9 enchaînements trouvés mais 1 seul juste, pour 4,5 s de plus par tâche. Deux pas collent trop facilement à
quelques exemples. Le code a été retiré.

**Ce qui est gardé : lire une règle par rôles.** Une règle locale apprise à l'étape 11 parle de couleurs précises
(« une case 3 à côté d'un 1 devient 1 »). Elle ne sert à rien quand la grille de test montre d'autres couleurs.
Pour les vues qui ne contiennent que des couleurs (voisins, rayons, couleur la plus proche…), Genesis apprend
maintenant aussi la même règle **par rôles** : la couleur de la case, le fond, le bord, la première autre couleur,
la deuxième… La sortie est dite de la même façon : « garde sa couleur », « devient le fond », « prend la couleur
de tel voisin ». Une règle apprise sur du rouge et du bleu vaut alors pour du vert et du jaune. Le fond doit être
de la même couleur dans tous les exemples et dans le test, car c'est par rapport à lui que les rôles se lisent.
Une vue nouvelle aide ces règles : la couleur différente la plus proche de chaque case.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 15 | Étape 16 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 36 | **43 (10,8 %)** |
| Tâches où Genesis répond | 39, dont 36 justes | 45, dont **43 justes** |
| 400 tâches d'entraînement | 99 | 103 |

**Méthode.** Réglé sur l'entraînement : 99, puis 104 avec les rôles, puis 103 en exigeant le même fond partout
(une tâche perdue, mais une règle plus sûre). Une vue « l'objet touche le bord » n'a rien apporté et a été retirée.
L'évaluation a été lancée une fois, à la fin.

**Lecture honnête.** Le gain est plus grand sur l'évaluation (+7) que sur l'entraînement (+4) : les tâches
d'évaluation changent plus souvent de couleurs entre exemples et test, et c'est exactement ce que les rôles
traitent. Genesis reste prudent, avec 2 réponses fausses sur 45.

## Étape 17 : Genesis fabrique ses propres outils (28 décembre 2026)

Branche `eval/17-tools`, posée sur `eval/16-compose`. Code : `genesis/grid_tools.py`, outils livrés dans
`genesis/data/grid_tools.json` (module `grids` 1.4.0). Rapport :
[`eval-2026-12-28-grid-tools.json`](../results/eval-2026-12-28-grid-tools.json).

**Ce qui a changé.** Genesis se fabrique des outils à partir de ses propres solutions, sur l'idée de DreamCoder
(une bibliothèque qui grandit avec les tâches résolues), en restant petit et exact :

1. **Éveil.** Il résout les tâches d'entraînement, dont les réponses sont connues, avec les outils qu'il a déjà.
2. **Sommeil.** Il découpe chaque programme qui a résolu une tâche en ses étapes. Chaque enchaînement de deux
   étapes ou plus devient un outil nommé, par exemple `crop∘dedupe` (enlever les lignes répétées, puis recadrer).
   Un outil déjà utilisé dans une solution compte pour ses étapes, donc les outils peuvent s'allonger d'un tour à
   l'autre.
3. **Usage.** Sur une tâche nouvelle, quand rien ne colle en un pas, Genesis essaie chaque outil seul, puis suivi
   ou précédé d'un pas ordinaire, ajusté sur les exemples comme d'habitude. Un programme de trois étapes devient
   ainsi accessible sans chercher toutes les combinaisons de trois, ce qui avait trop collé aux exemples à
   l'étape 16.

`python -m genesis tools learn` refait la boîte à partir des tâches d'entraînement (deux tours par défaut) et
l'enregistre dans `~/.genesis/grid_tools.json` ; `python -m genesis tools list` l'affiche. Sans fichier
personnel, Genesis utilise celle livrée avec le code : 12 outils appris en deux tours (103, puis 106 tâches
d'entraînement résolues, chiffre mesuré sur les tâches qui ont servi à fabriquer les outils, donc trop optimiste).

| ARC-AGI-1 | Étape 16 | Étape 17 |
|---|---:|---:|
| Mesure croisée : outils appris sur 200 tâches d'entraînement, essayés sur les 200 autres | 46 et 57 | **47 et 59** (+3, aucune réponse fausse de plus) |
| 400 tâches d'évaluation publique | 43 | **43** (inchangé) |
| Tâches où Genesis répond | 45, dont 43 justes | 45, dont 43 justes |

**Lecture honnête.** Les outils aident sur des tâches qui ressemblent à celles d'où ils viennent : trois tâches de
plus en mesure croisée, sans aucune réponse fausse. Ils n'aident pas encore sur l'évaluation, dont les tâches sont
plus variées : aucun des 12 outils n'y ouvre une tâche nouvelle. Le mécanisme reste, parce qu'il ne coûte rien en
justesse et que la boîte grandit chaque fois que Genesis résout de nouvelles tâches d'entraînement. Il ne grandit
pas pendant l'usage normal (chat, API), où la bonne réponse n'est pas connue.

## Étape 18 : réparer les symétries (28 décembre 2026)

Branche `eval/18-symmetry`, posée sur `main` après la PR #35. Code : `genesis/grid_objects.py` (module `grids`
1.5.0). Rapport : [`eval-2026-12-28-grid-symmetry.json`](../results/eval-2026-12-28-grid-symmetry.json).

**Ce qui a changé.**

- **Réparer une grille symétrique.** Beaucoup de tâches montrent un motif symétrique dont un morceau est caché
  sous une couleur. Genesis cherche les miroirs que toutes les cases visibles respectent : gauche-droite,
  haut-bas, les deux diagonales, avec un axe qui n'est pas forcément au centre de la grille. Un miroir doit couvrir
  au moins la moitié de la grille. Les cases cachées sont remplies depuis leurs cases miroirs, en enchaînant les
  miroirs si besoin. Quand la sortie est plus petite, Genesis rend ce qui était caché sous le rectangle.
- **Compléter un objet symétrique.** Chaque objet est complété en forme symétrique dans sa propre boîte
  (gauche-droite, haut-bas ou les deux), sur le fond seulement.
- **Plus rapide.** Le fond d'une grille est gardé en mémoire au lieu d'être recompté, et l'essai des outils de
  l'étape 17 calcule une seule fois le premier pas de chaque programme. Mêmes réponses, 343 s au lieu de 464 s pour
  les 400 tâches d'entraînement sur une machine de 4 cœurs.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 17 | Étape 18 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 43 | **50 (12,5 %)** |
| Tâches où Genesis répond | 45, dont 43 justes | 51, dont **50 justes** |
| 400 tâches d'entraînement | 103 | 111 |

**Méthode.** Réglé sur l'entraînement (103 → 111, aucune tâche perdue), évaluation lancée une fois, depuis une
copie figée du code.

**Lecture honnête.** Une tâche d'évaluation sur huit est résolue, avec une seule réponse fausse sur 51. Les
symétries sont un thème fréquent d'ARC, d'où ce gain. Il reste 350 tâches ratées.

## Étape 19 : motifs tamponnés et objets recoloriés selon une propriété (28 décembre 2026)

Branche `eval/19-stamps`, posée sur `eval/18-symmetry`. Code : `genesis/grid_objects.py` (module `grids` 1.6.0).
Rapport : [`eval-2026-12-28-grid-stamps.json`](../results/eval-2026-12-28-grid-stamps.json).

**Ce qui a changé.**

- **Tampons appris par couleur.** Dans beaucoup de tâches, chaque case d'une couleur dessine le même petit motif
  autour d'elle (une croix, des coins). Genesis apprend, pour chaque couleur, quelles cases voisines (jusqu'à deux
  cases de distance) prennent quelle couleur. Une case voisine n'entre dans le motif que si elle a pris la même
  couleur à chaque fois, au moins deux fois, et pour une couleur vue au moins deux fois : une seule fois peut être
  la case d'un autre tampon. Deux tampons qui veulent deux couleurs différentes sur une même case font abandonner.
- **Objets recoloriés selon une propriété.** Chaque objet prend une couleur quand une propriété est vraie et une
  autre sinon : le plus grand, le plus petit, il touche le bord, il est symétrique, c'est un rectangle plein, ou il
  a exactement tant de cases.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 18 | Étape 19 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 50 | **52 (13,0 %)** |
| Tâches où Genesis répond | 51, dont 50 justes | 53, dont **52 justes** |
| 400 tâches d'entraînement | 111 | 118 |

**Méthode.** Réglé sur l'entraînement : 111, puis 117 avec deux réponses fausses de plus, dues à des tampons vus
une seule fois ; la règle « au moins deux fois » donne 118 avec une seule réponse fausse de plus. Évaluation lancée
une fois, depuis une copie figée du code.

**Lecture honnête.** Le gain sur l'évaluation est plus petit que sur l'entraînement (+2 contre +7) : ces
opérations sont fréquentes dans les tâches d'entraînement, moins dans celles d'évaluation.

## Étape 20 : pavages avec rotations, motifs prolongés, moitiés et quarts (28 décembre 2026)

Branche `eval/20-tilings`, posée sur `eval/19-stamps`. Code : `genesis/grids.py` et `genesis/grid_objects.py`
(module `grids` 1.7.0). Rapport : [`eval-2026-12-28-grid-tilings.json`](../results/eval-2026-12-28-grid-tilings.json).

**Ce qui a changé.**

- **Pavage avec rotations.** La sortie est faite de copies de l'entrée, chaque bloc tourné ou retourné à sa façon
  (par exemple l'entrée, puis l'entrée tournée d'un quart de tour, à côté). Genesis trouve la transformation de
  chaque bloc sur les exemples.
- **Motif prolongé.** Une grille qui se répète est prolongée à la taille de la sortie (une taille fixe, ou un
  multiple de l'entrée), avec la plus petite période qui l'explique.
- **Moitiés et quart.** La moitié haute, basse, gauche, droite ou le quart en haut à gauche d'une grille, par
  exemple après un recadrage.
- **Pavage d'une grille par elle-même**, avec le noir comme fond même quand une autre couleur couvre plus de cases.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 19 | Étape 20 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 52 | **56 (14,0 %)** |
| Tâches où Genesis répond | 53, dont 52 justes | 58, dont **56 justes** |
| 400 tâches d'entraînement | 118 | 125 |

**Méthode.** Réglé sur l'entraînement (118 → 125, aucune tâche perdue), évaluation lancée une fois, depuis une
copie figée du code.

## Étape 21 : boîtes d'objets et blocs les plus remplis (28 décembre 2026)

Branche `eval/21-boxes`, posée sur `eval/20-tilings`. Code : `genesis/grid_objects.py` et `genesis/grid_rules.py`
(module `grids` 1.8.0). Rapport : [`eval-2026-12-28-grid-boxes.json`](../results/eval-2026-12-28-grid-boxes.json).

**Ce qui a changé.** Les cases vides de la boîte de chaque objet prennent une couleur ajustée (ou celle de
l'objet) ; la boîte de toutes les cases d'une couleur se remplit de cette couleur ; dans une grille coupée en
blocs, les blocs qui contiennent le plus d'une couleur se remplissent et les autres se vident ; une nouvelle vue de
règle locale regarde si la ligne ou la colonne d'une case est d'une seule couleur, quelle qu'elle soit.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 20 | Étape 21 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 56 | **56** (inchangé) |
| Tâches où Genesis répond | 58, dont 56 justes | 58, dont 56 justes |
| 400 tâches d'entraînement | 125 | 131 |

**Lecture honnête.** Six tâches d'entraînement de plus, aucune d'évaluation. Ces opérations ont été choisies en
regardant des tâches d'entraînement précises, et elles ne reviennent pas dans l'évaluation. C'est le signe que
l'ajout d'opérations une par une commence à moins rapporter. Le code est gardé parce qu'il n'ajoute aucune réponse
fausse.

## Étape 22 : symétries complètes et tampons sans couleur nommée (28 décembre 2026) — essayée, rien gardé

Compléter chaque objet par toutes les symétries de son carré, et des tampons appris sans nommer les couleurs
(« la case voisine prend la couleur de la case »), n'ont ouvert aucune tâche d'entraînement. Ils ont été retirés
sans mesurer l'évaluation : garder ce qui n'aide pas l'entraînement reviendrait à choisir en regardant
l'évaluation.

## Étape 23 : ce que devient chaque objet (28 décembre 2026)

Branche `eval/23-per-object`, posée sur `eval/21-boxes`. Code : `genesis/grid_objects.py` (module `grids` 1.9.0).
Rapport : [`eval-2026-12-28-grid-per-object.json`](../results/eval-2026-12-28-grid-per-object.json).

**Ce qui a changé.** Chaque objet de l'entrée change dans sa propre boîte : il reste, disparaît, se retourne,
tourne d'un demi-tour, se transpose, remplit sa boîte ou change de couleur. Le changement est choisi d'après une
propriété de l'objet (sa couleur, sa taille, sa forme, être le plus grand ou le plus petit, ou rien), par une table
apprise sur les exemples ; un objet dont la propriété n'a jamais été vue fait abandonner.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 21 | Étape 23 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 56 | **56** (inchangé) |
| Tâches où Genesis répond | 58, dont 56 justes | 58, dont 56 justes |
| 400 tâches d'entraînement | 131 | 134, avec une réponse fausse de moins |

**Lecture honnête.** Deux étapes d'affilée n'ont rien ajouté sur l'évaluation, alors qu'elles aident
l'entraînement. Les tâches d'évaluation demandent le plus souvent plusieurs idées à la fois : un seul pas, même plus
riche, ne suffit plus. La prochaine marche est une recherche plus profonde, de trois ou quatre pas, assez rapide
pour rester sous la limite de temps, ce qui demande de passer cette recherche en C.

## Étape 24 : chaînes de quatre opérations cherchées en C (28 décembre 2026)

Branche `eval/24-deep-search`, posée sur `main` après la PR #36. Code : `genesis/_grid_search.c` et
`genesis/grid_search.py` (module `grids` 2.0.0). Rapport : [`eval-2026-12-28-grid-deep.json`](../results/eval-2026-12-28-grid-deep.json).

**Ce qui a changé.**

- **Recherche profonde en C.** Quand rien d'autre ne colle, un noyau C cherche en largeur des chaînes de jusqu'à
  quatre opérations de grille (symétries, recadrage, gravité, masques d'une couleur, agrandissement, moitiés,
  doublons, miroirs, plus grand objet, contours, trous remplis, pavage, symétrisation), appliquées à la fois à toutes
  les entrées d'exemple et de test ; les états déjà vus sont sautés. Un état dont les grilles d'exemple sont les
  sorties attendues, exactement ou après un recoloriage cohérent, est une solution. Le noyau ne fait que proposer :
  chaque programme est refait en Python avec les mêmes opérations et gardé seulement s'il reproduit tous les
  exemples. Un test vérifie que chaque opération du noyau donne la même grille que sa jumelle en Python. Sans
  compilateur C, cette recherche est simplement sautée. Limite : 8 s de calcul par tâche.
- **Banc ARC plus rapide et plus strict.** `python -m genesis eval run --suite arc --workers 4` répartit
  maintenant les tâches sur plusieurs processus (même rapport, au détail près, que sur un seul : vérifié), et les
  réponses des grilles de test sont retirées avant que la tâche soit donnée à Genesis.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 23 | Étape 24 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 56 | **58 (14,5 %)** |
| Tâches où Genesis répond | 58, dont 56 justes | 61, dont **58 justes** |
| 400 tâches d'entraînement | 134 | 135 |

**Méthode.** Profondeur 3 sur l'entraînement : aucune tâche de plus ; profondeur 4 : une de plus. Une première
mesure de l'évaluation s'est bloquée sur une boucle sans fin du noyau quand sa table d'états était pleine ; corrigé
(table plus grande, arrêt à 75 %), puis mesuré une fois, et une seconde fois en parallèle pour vérifier que le
rapport est identique.

**Lecture honnête.** La recherche profonde ouvre peu de tâches avec ces opérations globales : ce qui manque aux
tâches ratées, ce sont surtout des opérations qui travaillent objet par objet. Elle est maintenant en place pour
que ces opérations y entrent ensuite.

## Étape 25 : une recherche guidée aussi profonde que le temps le permet (28 décembre 2026)

Branche `eval/25-guided-search`, posée sur `main` après la PR #37. Code : `genesis/_grid_search.c` (`gs_beam`),
`genesis/grid_search.py` et `genesis/grid_tools.py` (module `grids` 2.1.0). Rapport :
[`eval-2026-12-28-grid-guided.json`](../results/eval-2026-12-28-grid-guided.json).

**Pourquoi guidée.** Essayer toutes les chaînes devient impossible très vite : avec environ 55 opérations, il y a
plus de 10¹⁷ chaînes de 10 pas. Après la recherche complète jusqu'à 3 pas, Genesis lance donc une recherche en
faisceau : à chaque pas, il ne garde que les 500 états les plus proches des sorties attendues (part des cases qui
diffèrent, ou écart de taille et accord du coin commun quand la taille n'est pas la bonne), et il continue tant
qu'il se rapproche, jusqu'à 1000 pas, dans les 8 s de calcul permises par tâche. Les états déjà vus à n'importe
quelle profondeur sont sautés. Chaque état garde le lien vers son parent, donc une solution trouvée au pas 300
vient avec ses 300 opérations.

**Garder les chemins.** Les chaînes trouvées ainsi sur les tâches d'entraînement entrent dans la boîte à outils de
l'étape 17 (`python -m genesis tools learn`, maintenant sur plusieurs cœurs). La boîte livrée contient deux chemins
venus de la recherche en C, dont un de six opérations. Sur une tâche nouvelle, ils sont essayés avant toute
recherche.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 24 | Étape 25 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 58 | **59 (14,75 %)** |
| Tâches où Genesis répond | 61, dont 58 justes | 62, dont **59 justes** |
| 400 tâches d'entraînement | 135 | 137 (138 une fois les outils réappris) |

**Lecture honnête.** La recherche guidée trouve des chemins de 5 et 6 opérations que la recherche complète ne
pouvait pas atteindre, mais les tâches d'ARC demandent rarement de longues chaînes des mêmes opérations globales.
Une longue chaîne qui colle à deux ou trois exemples est aussi plus souvent un hasard : une réponse fausse de plus
à l'entraînement. Ce qui manque toujours, ce sont des opérations objet par objet dans ce moteur.

## Étape 26 : les opérations sur les objets dans le moteur en C (28 décembre 2026)

Branche `eval/26-object-search`, posée sur `main` après la PR #38. Code : `genesis/_grid_search.c` et
`genesis/grid_search.py` (module `grids` 2.2.0). Rapport :
[`eval-2026-12-28-grid-objects-c.json`](../results/eval-2026-12-28-grid-objects-c.json).

**Ce qui change.** Le moteur en C ne connaissait que des opérations sur la grille entière. Il connaît maintenant
16 opérations objet par objet, écrites comme leurs jumelles de `genesis/grid_objects.py` : extraire l'objet qui se
distingue (forme unique, couleur unique, le plus grand, le plus petit, le plus de couleurs), faire glisser chaque
objet dans une direction, relier les cases d'une même couleur, rendre chaque objet symétrique dans sa boîte et
remplir la boîte de chaque objet. Elles s'enchaînent avec les autres dans la recherche complète comme dans la
recherche guidée.

**Mêmes résultats qu'en Python.** Quand deux couleurs sont à égalité dans un objet, ou que deux cases miroirs
tombent au même endroit, le résultat dépend de l'ordre dans lequel Python parcourt les cases. Le noyau suit
exactement ce parcours. Sur 300 grilles tirées au hasard, soit environ 3 300 essais, les 16 opérations donnent
la même grille en C et en Python.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 25 | Étape 26 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 59 | **60 (15 %)** |
| Tâches où Genesis répond | 62, dont 59 justes | 63, dont **60 justes** |
| 400 tâches d'entraînement | 137 | 140 |

**Lecture honnête.** Le moteur trouve maintenant des chaînes comme « enlever les lignes répétées, remplir les
boîtes des objets, recommencer », mais le gain reste d'une tâche en évaluation. La recherche par tâche prend aussi
environ deux fois plus de temps, toujours dans la limite fixée.

## Étape 27 (écartée) : un automate de règles locales, puis choisir un objet par propriété (28 décembre 2026)

Deux pistes essayées sur les tâches d'entraînement, aucune gardée.

- **Automate de règles locales répétées.** Apprendre une règle de voisinage (4 ou 8 voisins, leurs couleurs,
  leur nombre) qui, répétée jusqu'à ce que plus rien ne change, mène de l'entrée à la sortie. La règle s'ajuste
  sur 219 tâches d'entraînement, mais ne donne la bonne réponse que sur 2 tâches déjà résolues : elle apprend par
  cœur au lieu de comprendre. Rien n'a été mesuré sur l'évaluation.
- **Choisir un objet ou une couleur selon 9 propriétés** (cases, aire de la boîte, trous, couleurs, densité,
  position), 144 réglages ajustés sur les exemples. Entraînement 140 → 143, mais évaluation 60 → **59** : un
  réglage qui colle aux exemples par hasard empêche la recherche plus profonde de tourner. Mesuré deux fois (la
  seconde en les rangeant après les programmes d'un pas), 59 les deux fois. Écarté.

## Étape 28 : utiliser les trois essais (28 décembre 2026)

Branche `eval/28-fill-attempts`, posée sur l'étape 26. Code : `genesis/grids.py`. Rapport :
[`eval-2026-12-28-grid-fill.json`](../results/eval-2026-12-28-grid-fill.json).

**Ce qui change.** ARC accepte trois réponses par grille de test. Avant, Genesis ne lançait ses outils et la
recherche en C que si rien d'autre ne collait, même quand il ne proposait qu'une réponse. Maintenant, tant que
les programmes simples et les règles locales donnent moins de trois réponses différentes, il lance aussi ses
outils, puis la recherche en C, et leurs réponses prennent les essais restants, après les autres.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 26 | Étape 28 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 60 | **62 (15,5 %)** |
| Tâches où Genesis répond | 63, dont 60 justes | 65, dont **62 justes** |
| 400 tâches d'entraînement | 140 | 143 |

**Coût.** La recherche en C tourne plus souvent, donc le banc complet prend environ un tiers de temps en plus,
toujours dans la limite par tâche.

## Étape 29 : rayons depuis la pointe des objets, priorité aux croisements (28 décembre 2026)

Branche `eval/29-rays`, posée sur l'étape 28. Code : `genesis/grid_objects.py`. Rapport :
[`eval-2026-12-28-grid-rays.json`](../results/eval-2026-12-28-grid-rays.json).

**Essayé d'abord, écarté.** Le choix d'un objet par propriété de l'étape 27, remis par-dessus l'étape 28 :
entraînement 143 → 145, mais évaluation 62 → 61. Écarté pour de bon.

**Ce qui est gardé.** Deux ajouts aux rayons (lignes tirées depuis les cases d'une couleur) :

- **Depuis la pointe.** Un rayon peut partir seulement de la case de chaque objet qui est la plus avancée dans sa
  direction, au lieu de toutes ses cases. Un carré de 2 × 2 tire ainsi une seule diagonale depuis son coin.
- **Priorité aux croisements.** Quand des rayons de couleurs différentes se croisent, Genesis apprend dans les
  exemples quelle couleur passe par-dessus laquelle, et en déduit un ordre.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 28 | Étape 29 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 62 | 62 |
| Tâches où Genesis répond | 65, dont 62 justes | 65, dont 62 justes |
| 400 tâches d'entraînement | 143 | **145** |

**Lecture honnête.** Deux tâches d'entraînement de plus, sans réponse fausse de plus, mais rien de nouveau sur
l'évaluation. Gardé parce que ça ne coûte rien et généralise une opération existante.

## Étape 31 : l'analyste des suites, plus juste et plus riche (29 décembre 2026)

Branche `eval/31-sequences`, posée sur `main` après la PR #39. Code : `genesis/sequences.py` (module `induction`
1.3.0). Rapport : [`eval-2026-12-29-sequences.json`](../results/eval-2026-12-29-sequences.json). Réglé sur
l'échantillon de développement (398 suites, graine 7), mesuré sur les 410 suites de test (graine 2026).

- **Un motif qui se répète n'était plus compté deux fois.** Ses premiers termes sont à la fois le motif et ses
  paramètres : l'analyste les comptait deux fois, et rejetait par exemple pgcd(n, 8), une période de 8 vue 1,75
  fois sur 14 termes. Il faut maintenant revoir la plus grande partie du motif (au moins 6 termes, ou tout le
  motif s'il est plus court).
- **50 fonctions de n de plus** parmi ses fonctions innées : pgcd(n, k), n mod k, n div k pour k de 2 à 12, cube,
  3^n, racine entière, nombre de facteurs premiers, plus petit facteur premier, Moebius, nombres de Catalan,
  partitions, chiffres. Seulement avec des coefficients entiers : une fraction d'une de ces fonctions colle par
  hasard à des suites creuses.
- **Essayé, écarté** : les sommes de deux fonctions innées (pi(n) + prime(n), par exemple). Elles collent trop
  souvent par hasard : 21 réponses fausses de l'analyste sur 46 en développement, contre 6 sur 29 sans elles.

| OEIS, 410 suites de test, 5 termes après 14 | Étape 12 | Étape 31 |
|---|---:|---:|
| Suites trouvées | 50 | **51** |
| Réponses de l'analyste justes | 22 sur 25 | 25 sur 32 |
| Développement (398 suites) | 53 | 55 |

**Lecture honnête.** Le gain est d'une suite sur le test. Avec 14 termes seulement, les familles plus riches
collent vite par hasard, et l'analyste reste un peu moins sûr qu'avant (78 % de réponses justes au lieu de 88 %).

## Étape 33 : un réseau qui apprend chaque tâche pendant le test (29 décembre 2026)

Branche `eval/33-learner`. Code : `genesis/grid_learner.py` (module `grids` 2.3.0). Rapport :
[`eval-2026-12-29-grid-learner.json`](../results/eval-2026-12-29-grid-learner.json).

**Ce qui change.** Jusqu'ici, Genesis cherchait parmi des opérations écrites d'avance. Pour une tâche dont les
sorties ont la taille des entrées, un petit réseau de neurones du moteur de Genesis (`genesis.nn`) apprend
maintenant la tâche à partir de ses seuls exemples, au moment du test : il prédit la couleur de chaque case de
sortie à partir de la fenêtre de 5 × 5 cases autour d'elle. Les exemples sont aussi montrés tournés et retournés
(8 symétries) ; le réseau part de zéro, s'entraîne environ une seconde, puis est oublié. Rien ne vient d'une autre
tâche ni d'un modèle extérieur.

**Garde-fous.** Il ne répond que s'il retrouve exactement toutes les sorties des exemples et, quand il y a au moins
trois exemples, s'il devine aussi un exemple qu'on lui a caché pendant un premier apprentissage. Sans ce second
test, sur l'entraînement, il répondait 59 fois dont 42 fausses ; avec lui, 23 fois dont 8 fausses. Il ne prend
qu'un essai resté libre, après toutes les autres méthodes.

| ARC-AGI-1, tâches résolues (3 essais) | Étape 29 | Étape 33 |
|---|---:|---:|
| 400 tâches d'évaluation publique | 62 | 62 |
| Tâches où Genesis répond | 65, dont 62 justes | 67, dont 62 justes |
| 400 tâches d'entraînement | 145 | **149** |

**Essayé, écarté** (réglé sur l'entraînement) : couleurs échangées en plus des symétries (moins de bonnes
réponses), 800 pas au lieu de 400, une fenêtre de 7 × 7, deux exemples cachés au lieu d'un, et (étape 34) des
lignes dans 8 directions et les couleurs de la ligne et de la colonne de chaque case : entraînement 149 → 151, mais
évaluation toujours à 62 avec 73 réponses dont 11 fausses.

**Lecture honnête.** C'est la première partie de Genesis qui apprend une tâche au lieu de la chercher. Elle résout
4 tâches d'entraînement que rien d'autre ne résolvait, mais aucune tâche d'évaluation de plus : les tâches
d'évaluation demandent de comprendre des objets et des règles que des fenêtres de cases ne suffisent pas à voir.

## Étape 32 : le modèle de langage français, entraîné deux fois plus longtemps (29 décembre 2026)

Branche `eval/32-language-longer-2`. Code : `genesis/bench/lm.py` (`GPT_AFTER`, 24 000 pas au lieu de 12 000).
Rapport : [`eval-2026-12-29-language-longer.json`](../results/eval-2026-12-29-language-longer.json).

**Pourquoi.** À la fin de l'étape 9, le modèle apprenait encore. Sur la partie de développement, le même modèle
entraîné 24 000 pas passe de 1,514 à 1,451 bit par octet (courbe : 1,82 à 3 000 pas, 1,60 à 9 000, 1,51 à 15 000,
1,48 à 18 000, 1,46 à 21 000). Le modèle, son moteur et ses 19 romans libres ne changent pas.

| Texte de test (plus bas = mieux) | Étape 9 | Étape 32 |
|---|---:|---:|
| TinyGPT de Genesis seul | 1,521 | **1,459** |
| Mélange avec son n-gramme | 1,435 | **1,402** |
| n-gramme seul | 1,527 | 1,527 |
| Compression zlib, pour comparer | 2,971 | 2,971 |

Environ 2 h 30 d'entraînement sur 4 cœurs, sans processeur graphique. Après « Le lendemain matin, », il écrit :
« on entendait la porte. Mais l'autre sortit, elle ne la regarda personne. Ce fut avec sa fille.--Ah! elle est
forte, s'il est arriv… ». Les phrases sont mieux construites, le sens reste flou.

## Étape 35 (écartée) : apprendre à apprendre (29 décembre 2026)

**Idée.** Avant d'apprendre une tâche, le réseau de l'étape 33 partirait de poids appris d'abord sur des milliers
de tâches : les tâches d'entraînement dont la taille ne change pas, et 2 000 tâches que Genesis invente en lançant
une ou deux de ses opérations au hasard sur de vraies grilles.

**Mesure.** Les 400 tâches d'entraînement sont coupées en deux moitiés fixes : la première sert à cet apprentissage
préalable, la seconde (183 tâches) à la mesure. Rien n'a été mesuré sur l'évaluation.

| Seconde moitié de l'entraînement | Réponses | Justes | Fausses |
|---|---:|---:|---:|
| Réseau parti de zéro (étape 33) | 9 | **8** | 1 |
| Parti des poids appris (tâches réelles et inventées) | 9 | 6 | 3 |
| Parti des poids appris (tâches réelles seules, 20 000 pas) | 5 | 3 | 2 |
| Parti des poids appris, 1 000 pas sur la tâche | 9 | 6 | 3 |

Partir de poids appris ailleurs donne au réseau des habitudes qu'une tâche nouvelle, vue en trois exemples, ne
suffit pas à corriger. Écarté.

## Étape 36 : raisonner sur des problèmes écrits (29 décembre 2026)

Branche `eval/36-word-problems`. Code : `genesis/word_problems.py`, `genesis/bench/gsm8k.py`.
Rapport : [`eval-2026-12-29-gsm8k.json`](../results/eval-2026-12-29-gsm8k.json).

**Idée.** Genesis ne connaît pas la réponse d'avance : il relève les nombres du problème et construit un calcul pas
à pas, en essayant plusieurs chemins à la fois. Pour choisir ses pas, il apprend sur les solutions détaillées de
l'entraînement GSM8K (chaque calcul `<<a×b=c>>` y devient un pas à reproduire) : quels nombres combiner, avec quelle
opération, et quand s'arrêter. Rien n'est préentraîné, aucun autre modèle n'est utilisé.

**Réglages.** Choisis sur 500 problèmes de l'entraînement mis de côté (graine 0), appris sur les 7 000 autres :

| Développement (200 puis 500 problèmes) | Justes |
|---|---:|
| Première version, 1 500 problèmes, 2 passes | 3/120 |
| 7 000 problèmes, 4 passes | 8/200 |
| + nombres déjà utilisés, dernier résultat, nombres de la question encore libres | **19/200**, 43/500 |
| + 7 constantes de plus (5, 6, 8, 30, 365…) | 16/200, écarté |
| + 5 passes, faisceau de 40 | 17/200, écarté |
| + lien entre l'unité d'un nombre et les mots de la question | 39/500, écarté |

Le modèle final apprend sur les 7 473 problèmes d'entraînement (5 569 solutions lisibles), puis les 39 000 poids
les plus petits (moins de 0,02) sont retirés : 47/500 en développement, fichier de 1,7 Mo.

**Test (lancé une fois).**

| GSM8K test, 1 319 problèmes | Justes |
|---|---:|
| GENESIS | **104** (7,9 %) |
| Témoin : le dernier nombre du problème | 28 |
| Témoin : la somme de ses nombres | 13 |

Parmi les 104, 65 tiennent en 2 pas, 29 en 3, 10 en 4 à 6. Environ 2,7 s par problème. Genesis répond toujours,
même quand il n'est pas sûr. Ce qui manque surtout : comprendre les phrases (qui a quoi, ce qui change), pas
seulement repérer leurs nombres. Les grands modèles de langage dépassent 90 % ici, après un apprentissage sur des
milliards de textes.

## Étape 37 : le réseau de langage qui s'agrandit seul (29 décembre 2026)

Branche `eval/37-growing`. Code : `genesis/nn/grow.py`, `genesis/nn/guard.py`, `genesis/resource_agent.py`,
`genesis/nn/devices.py`.

**Essai.** Même modèle que l'étape 32 (TinyGPT, dimension 128, 24 000 pas, mêmes romans), mais parti de 4 couches
et libre d'en ajouter 2 chaque fois qu'il gagne moins de 3 % en 3 000 pas, si la mémoire et le temps donné
(6 heures) le permettent. Mesures sur la partie de développement, jamais sur le test.

| Pas | 4 couches fixes (étape 32) | Réseau qui s'agrandit | Couches après la mesure |
|---:|---:|---:|---:|
| 3 000 | 1,82 | 1,820 | 4 |
| 9 000 | 1,60 | 1,599 | 4 |
| 12 000 | | 1,552 | 6 |
| 15 000 | 1,51 | 1,513 | 8 |
| 18 000 | 1,48 | 1,480 | 10 |
| 21 000 | 1,46 | 1,462 | 12 |
| 24 000 | **1,451** | 1,452 | 12 |

Le réseau a grandi comme prévu (2,65 millions de poids, 416 Mo pour l'apprentissage, toujours autorisé par la
machine) sans rien oublier, mais les couches ajoutées tard, quand le pas d'apprentissage est déjà petit, n'ont pas
eu le temps de servir. Le banc garde 4 couches. La croissance servira mieux plus tôt ou avec plus de pas.

**Le gardien en vrai.** Quand la mesure ARC a chargé le processeur (charge 6 pour 4 cœurs), il a réduit les lots de
moitié puis les a remis. La machine a redémarré deux fois (vers 17 h 20 et 18 h 10) : la première fois, avant les
points de reprise, l'essai a été perdu ; la seconde, il a repris au pas 5 500 au lieu de repartir de zéro.

## Étape 38 : Qwen3 dans le moteur de Genesis (30 décembre 2026)

Branche `eval/42-qwen`. Essai à part, demandé « pour voir » : un petit modèle ouvert déjà entraîné, Qwen3-0.6B
(licence Apache 2.0), lancé sur le moteur de Genesis, et associé à Genesis qui fait les calculs.

**Méthode.** 60 problèmes du test GSM8K tirés au hasard (graine 7), une seule passe, réponses gloutonnes, 220
mots au plus. Consigne : « Solve the problem step by step. Write each calculation as `a * b = c`. End with: The
answer is N. », sans phase de réflexion. Trois façons sur les mêmes problèmes : Qwen seul ; Qwen avec les calculs
exacts de Genesis ; Genesis seul (l'étape 36). Machine : 4 cœurs, sans carte graphique, partagée avec un autre
essai ; 3 à 5 minutes par problème.

| | Justes sur 60 |
|---|---:|
| Qwen3-0.6B seul | **33** (55 %) |
| Qwen3-0.6B, calculs faits par Genesis | 28 (47 %) |
| Genesis seul (étape 36) | 4 (6,7 %) |

Sur les 60 : 28 réussis par les deux façons de Qwen, 5 réussis par Qwen seul et ratés quand Genesis calcule,
aucun dans l'autre sens. Genesis seul en réussit 1 que Qwen rate. 60 problèmes, c'est peu : l'écart de 5 entre les
deux façons de Qwen reste dans l'incertitude, mais rien ne montre que les calculs exacts aident.

**Ce que ça dit.** Qwen fait peu d'erreurs de calcul ; ses erreurs viennent de la lecture et du raisonnement.
Remplacer un chiffre au milieu de sa phrase le fait parfois partir sur un autre chemin. Pour associer les deux, il
vaudrait mieux que Genesis vérifie la réponse finale (refaire le calcul avec les nombres du problème) plutôt que
d'écrire à la place de Qwen. Le calcul reconnaît `a * b =` mais pas l'écriture LaTeX `\times`, que Qwen emploie
parfois.

## Étape 39 : la règle construite par Genesis sur les grilles ARC (30 décembre 2026)

Branche `eval/40-arc-new`. Code : `genesis/grid_tree.py`.

**Pourquoi.** Des 251 tâches d'entraînement ratées, 97 gardent la grille et ajoutent seulement des cases, 39 en
changent de plusieurs façons et 22 recolorent. Les règles locales exigent qu'un test montre une vue déjà vue ; un
arbre de questions simples n'a pas besoin de cela.

**Réglage sur l'entraînement seul** (nouvelles tâches résolues par l'arbre / réponses fausses de l'arbre sur des
tâches que Genesis ne résolvait pas) :

| Réponses au plus | Questions au plus | Refus si plus de | Nouvelles | Fausses |
|---:|---:|---|---:|---:|
| **8** | **5** | **un tiers des cases changées** | **9** | **9** |
| 12 | 6 | un tiers | 9 | 9 |
| 8 | 5 | un quart | 7 | 9 |
| 16 | 7 | la moitié | 10 | 10 |

| | Avant | Après |
|---|---:|---:|
| Entraînement (400) | 149 | 158 |
| Évaluation (400), mesurée une fois | 62 (62 justes sur 67 réponses) | **68** (68 justes sur 77 réponses) |

Exemples de règles construites (entraînement) : « si la case est de couleur 3 : la couleur la plus proche, sinon
garder » ; « si la case est du fond : si elle n'est pas enfermée : 3, sinon 2 ; sinon garder ». La règle construite
explique 7 des 68 tâches d'évaluation résolues.

## Étape 40 : les règles construites pour les grilles qui changent de taille (31 décembre 2026)

Branche `eval/44-arc-resize`. Code : `genesis/grid_resize.py`.

**Pourquoi.** Des tâches d'entraînement ratées après l'étape 39, 75 ont une réponse d'une autre taille que la
question : 19 de taille fixe sans rapport simple, 18 de taille variable, une dizaine agrandies 2 ou 3 fois, et
plusieurs coupées en parties.

**Essai sur l'entraînement seul**, la règle construite pour une nouvelle taille seule : 28 tâches répondues,
27 justes, 6 que Genesis ne résolvait pas encore et 1 réponse fausse sur une tâche qu'il ne résolvait pas.

| | Étape 39 | Étape 40 |
|---|---:|---:|
| Entraînement (400) | 158 | 164 |
| Évaluation (400), mesurée une fois | 68 (68 justes sur 77 réponses) | **77** (77 justes sur 86 réponses) |

Les 9 tâches d'évaluation gagnées le sont toutes par la règle construite pour une nouvelle taille ; aucune n'est
perdue. Exemples de règles construites (entraînement) : « 2 parties l'une sous l'autre avec une ligne : si la case
de la partie 1 est du fond, la case de la partie 2, sinon garder » ; « agrandie 3 fois : si la case dont elle
grandit est de couleur 2, la case qu'elle répète, sinon le fond ».

## Étape 41 : les grilles coupées par des lignes (1er janvier 2027)

Branche `eval/46-arc-blocks`. Code : `genesis/grid_resize.py` (`_split`, `_blocks_way`, `_block_parts_way`).

**Pourquoi.** Sur les 236 tâches d'entraînement encore ratées après l'étape 40, 143 gardent la taille, 57 la
changent, et 36 ont des lignes pleines qui coupent la grille en blocs (24 de même taille, 12 de taille nouvelle).
Cette étape traite les 12 de taille nouvelle.

| | Étape 40 | Étape 41 |
|---|---:|---:|
| Entraînement (400) | 164 | 166 |
| Évaluation (400), mesurée une fois | 77 (77 justes sur 86 réponses) | **78** (78 justes sur 87 réponses) |

Règles construites (entraînement) : « une case par bloc : colorée si son bloc a 2 cases colorées, sinon le fond » ;
« la taille d'un bloc : la première couleur trouvée dans les blocs 1, 2, 3 puis 4 ». Les 24 tâches de même taille
avec des lignes restent à faire : elles demandent que les règles par case voient aussi leur bloc.

## Piste écartée : les règles par case voient leur bloc (1er janvier 2027)

Branche `eval/47-arc-block-cells`, non fusionnée. Pour les 24 tâches d'entraînement ratées dont la grille, coupée
par des lignes pleines, garde sa taille, `grid_tree.py` donne à chaque case 15 questions de plus : est-elle sur une
ligne, la ligne et la colonne de son bloc, la seule couleur et le nombre de cases colorées de son bloc, sa place dans
le bloc, la seule couleur des blocs voisins, la couleur de deux blocs égaux de part et d'autre, et la case à la même
place dans le premier bloc et dans le bloc le plus rempli.

| | Étape 41 | Avec les questions sur les blocs |
|---|---:|---:|
| Entraînement (400) | 166 | 168 (2 gagnées, aucune perdue) |
| Évaluation (400), mesurée une fois | **78** (78 justes sur 87 réponses) | 78 (78 justes sur 87 réponses) |

Les deux tâches d'entraînement gagnées ne se retrouvent pas dans l'évaluation : rien n'y change.

