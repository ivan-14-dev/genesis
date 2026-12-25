# Évaluation sur des tests publics

Jusqu'ici, Genesis n'était mesuré que sur des mondes qu'il génère lui-même. `genesis eval` le mesure sur des
tests publics reconnus, téléchargés depuis leur source officielle, jamais utilisés pour l'entraîner ou le régler.
Chaque rapport garde la version du jeu de données, les éléments tirés, le commit de Genesis et des témoins
simples, pour qu'un score se reproduise et se compare d'une version à l'autre.

## Utilisation

```bash
python -m genesis eval fetch                                   # OEIS (échantillon), ARC-AGI-1, bAbI dans ~/.genesis/bench
python -m genesis eval run --out results/eval-AAAA-MM-JJ.json  # les trois suites, un rapport JSON
python -m genesis eval run --suite oeis --shown 25 --out results/eval-oeis-25.json
python -m genesis eval fetch --suite babi --babi-archive ~/Téléchargements/tasks_1-20_v1-2.tar.gz
```

`fetch` a besoin de `git`. L'OEIS compte environ 400 000 fichiers : le dépôt est cloné sans contenu, puis seuls
les fichiers tirés (500 par défaut, graine 2026) sont récupérés. La liste vient de git lui-même, donc ce petit
téléchargement donne exactement le même échantillon qu'un clone complet. `run` lance chaque élément dans son
propre processus, avec une mémoire neuve et une limite de temps (`--timeout`, 60 s par défaut) : rien de ce qui est
appris sur un élément ne passe au suivant.

## Les trois suites

| Suite | Source | Tâche | Notation |
|---|---|---|---|
| `oeis` | [oeis/oeisdata](https://github.com/oeis/oeisdata), CC BY-SA 4.0 | Lire les 14 premiers termes un par un, prédire les 5 suivants | Les 5 termes exacts ; seuls les termes et mots-clés sont lus |
| `arc` | [fchollet/ARC-AGI](https://github.com/fchollet/ARC-AGI), Apache 2.0 | 400 tâches d'évaluation publique : déduire une grille de sortie de 2 à 5 exemples | Grille exacte, un essai |
| `babi` | tâches bAbI 1 à 20, version 1.2, anglais | Lire une histoire phrase par phrase dans le chat, répondre aux questions | Réponse structurée seulement (voir plus bas) |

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
