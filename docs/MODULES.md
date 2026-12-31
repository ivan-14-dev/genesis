# Les modules de la famille Genesis

Genesis est une famille de modules versionnés (`genesis/family.py`). Le chef d'orchestre choisit le module de
chaque réponse et le nomme (`meta["module"]`). `python -m genesis family` affiche la liste à jour avec le dernier
score public de chaque module ; `python -m genesis family --compare AVANT.json APRÈS.json` signale une régression.
L'historique des changements est dans [`../CHANGELOG.md`](../CHANGELOG.md).

## `induction` 1.3.0 : suites et mondes causaux

- **Rôle.** Trouver la règle d'une suite ou d'un monde à partir de peu d'observations, et l'analyste de suites.
- **Fichiers.** `induction.py` (apprenant terme par terme, scores bayésiens), `search.py` et `_search.c` (recherche
  d'expressions), `linear.py`, `expressions.py`, `library.py` (formes déjà vues), `sequences.py` (analyste exact,
  familles dans `sequences.FAMILIES`).
- **S'en servir.** Dans le chat, taper une suite ; en Python, `agent.analyse_sequence(termes, k)` ; par HTTP,
  `POST /api/v1/sequence` (voir [`INTEGRATION.md`](INTEGRATION.md)).
- **Score.** OEIS, 410 suites : 51 prédites (étape 31).

## `logic` 1.0.0 : classes et relations enseignées

- **Rôle.** Retenir des faits (« un dax est un animal ») et en déduire d'autres en citant les prémisses.
- **Fichier.** `semantic.py`.
- **S'en servir.** Dans le chat, énoncer des faits puis poser une question.

## `reader` 1.0.0 : lire des histoires

- **Rôle.** Changer de la prose en faits avec des cadres de phrase appris sur démonstrations, puis répondre.
- **Fichiers.** `reader.py` (opérateurs dans `reader.OPERATORS`, questions dans `reader.QUESTIONS`),
  `reader_demos.py`.
- **S'en servir.** Dans le chat, un message de plusieurs phrases suivi d'une question.
- **Score.** Cas de logique en prose : 6 sur 6 (étape 3). bAbI se mesure avec `--suite babi` une fois les données
  téléchargées.

## `vision` 1.0.0 : règles à partir de pixels

- **Fichier.** `vision.py`. **S'en servir.** `python -m genesis vision`. Mesuré sur les mondes internes
  (`docs/RESULTS.md`).

## `grounding` 1.0.0 : objets, mots et constructions

- **Fichiers.** `grounding.py`, `grounded_language.py`, `constructions.py`. **S'en servir.**
  `python -m genesis grounded`, et dans le chat pour apprendre des mots à partir d'objets.

## `language` 1.0.0 : la faculté de langage et le modèle maison

- **Rôle.** Comprendre et produire du français et de l'anglais simples ; modèle de langage appris de zéro.
- **Fichiers.** `language.py`, `lexicon.py`, `lm/ngram.py`, `lm/bpe.py`, `lm/registry.py`, moteur neuronal dans
  `genesis/nn` (calcul en C, AVX-512 si présent).
- **S'en servir.** `python -m genesis lm …`, ou `python -m genesis eval run --suite lm` pour le mesurer.
- **Score.** 1,402 bit par octet sur le texte de test, `TinyGPT` mélangé au n-gramme (étape 32).

## `grids` 2.5.0 : grilles de couleurs (ARC)

- **Rôle.** Déduire la transformation d'une grille à partir de 2 à 5 exemples.
- **Fichiers.** `grids.py` (programmes globaux, liste dans `grids.OPERATIONS`), `grid_rules.py` (règles locales,
  vues dans `grid_rules.VIEWS`, aussi lues par rôles pour `grid_rules.COLOUR_VIEWS`), `grid_objects.py` (objets, lignes, motifs, symétries, tampons, propriétés d'objets, pavages, motifs prolongés, blocs, petites réponses, liste dans
  `grid_objects.OPERATIONS`), `grid_tools.py` et `data/grid_tools.json` (outils que Genesis fabrique à partir de ses
  solutions : `python -m genesis tools list`, `python -m genesis tools learn`), `grid_search.py` et `_grid_search.c`
  (chaînes d'opérations sur la grille et sur ses objets cherchées en C : toutes jusqu'à 3 pas, puis une recherche guidée jusqu'à 1000 pas), `grid_learner.py` (un réseau
  appris de zéro sur les seuls exemples de chaque tâche, au moment du test), `grid_tree.py` (une règle que Genesis
  construit lui-même : un petit arbre de questions sur ce que voit chaque case), `grid_resize.py` (la même règle
  construite quand la réponse change de taille : parties, grille agrandie ou réduite).
- **S'en servir.** `grids.solve(task)` donne jusqu'à 3 réponses par grille de test, chacune avec le nom du programme
  qui l'a produite ; par HTTP, `POST /api/v1/grid`. Genesis ne répond pas quand rien n'explique tous les exemples.
- **Score.** ARC-AGI-1 évaluation : 77/400, 77 justes sur 86 réponses (étape 40).

## `arithmetic` 1.0.0 : problèmes écrits

- **Fichiers.** `word_problems.py`, `data/word_problems.json` (61 660 poids appris, 1,7 Mo).
- **Ce qu'il fait.** Lit les nombres d'un problème en anglais et leur contexte (l'unité, le mot qui précède, les mots
  de la question), puis cherche en faisceau (24 chemins gardés, 8 pas au plus) une suite d'opérations
  (+ − × ÷) sur ces nombres, quelques constantes (2, 3, 4, 7, 10, 12, 24, 52, 60, 100, 1 000) et les résultats déjà
  calculés. Chaque pas est noté par un modèle log-linéaire appris sur les solutions détaillées de l'entraînement
  GSM8K (environ 100 000 caractéristiques, les plus petits poids retirés). Il rend la réponse et chaque pas.
- **S'en servir.** `python -m genesis words solve "…"`, `python -m genesis words learn --train …`.
- **Score.** GSM8K test : 104/1 319 (étape 36).

## `planning` 1.0.0 : atteindre des buts

- **Fichier.** `planner.py`. **S'en servir.** `python -m genesis eval run --suite planning`.
- **Score.** 443 buts atteints sur 510 (étape 7).

## `external.qwen` : Qwen3-0.6B sur le moteur de Genesis (essai, étape 38)

Pas un module de la famille : un modèle d'Alibaba Cloud (licence Apache 2.0, jointe dans
`genesis/external/LICENSES/`) que Genesis fait tourner sur son propre moteur. `Qwen3(dossier)`, `.chat(question)`,
`generate_with_calculator(modèle, texte)`. Commandes : `python -m genesis qwen fetch|ask`.

## Autour de la famille

- `hardware.py` : ce que la machine offre et le profil choisi (`python -m genesis hardware`).
- `resource_agent.py` : l'agent des ressources, qui lit le matériel par ses pilotes, choisit où calculer et règle
  le matériel dans ses limites (`python -m genesis agent`, voir [`INTEGRATION.md`](INTEGRATION.md)).
- `nn/devices.py` : le calcul sur processeur, cartes graphiques NVIDIA ou AMD, ou les deux.
- `nn/grow.py` et `nn/guard.py` : le réseau qui ajoute lui-même des couches quand il apprend moins vite, et le
  gardien qui protège la machine pendant l'apprentissage.
- `chat_server.py` : le serveur web, le chat et l'API `/api/v1/…`.
- `genesis/bench` : les bancs publics (`python -m genesis eval`).
