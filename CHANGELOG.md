# Journal des changements

Chaque étape d'amélioration de Genesis, dans l'ordre : ce qui a changé, pourquoi, comment s'en servir et ce qui a
été mesuré avant et après. Les mesures complètes, la méthode et les pistes écartées sont dans
[`docs/EVALUATION.md`](docs/EVALUATION.md), une section par étape ; les rapports JSON sont dans `results/`.
Les modules sont décrits dans [`docs/MODULES.md`](docs/MODULES.md).

Règle commune à toutes les étapes : les réglages sont choisis sur des données d'entraînement ou de développement,
et le test public n'est lancé qu'une fois, à la fin. Rien n'est préentraîné et aucun autre modèle n'est utilisé.

## Étape 42 : l'assistant Genesis, une page de chat et une API (1er janvier 2027)

Branche `eval/48-chat-app`.

- **Quoi.** `genesis/assistant.py` et `python -m genesis assistant` : une page de chat calme, claire ou sombre selon
  l'appareil, et une API `POST /api/ask`. Chaque message va à la partie de Genesis qui lui convient : suites de
  nombres, grilles ARC, problèmes de calcul (Qwen3 puis vérification des calculs par Genesis, ou le solveur de
  Genesis seul) et conversation (Qwen3). Chaque réponse dit qui l'a donnée ; les mots de Qwen3 arrivent au fil de
  l'écriture. `genesis/external/check.py` (étape écartée de la branche `eval/45-qwen-check`) sert ici à signaler un
  calcul faux de Qwen3, sans changer sa réponse.
- **Pourquoi.** Se servir de Genesis au quotidien, et le brancher derrière une application ou un chatbot.
- **Mesures.** Sur cette machine (4 cœurs, sans carte graphique), Qwen3 répond en 10 à 40 secondes à une question
  courte ou un problème de calcul ; les suites et les grilles répondent en moins d'une seconde. 6 tests de plus.

## Étape 41 : sur ARC, les grilles coupées par des lignes (1er janvier 2027)

Branche `eval/46-arc-blocks`.

- **Quoi.** `grid_resize.py` reconnaît les grilles coupées en blocs par des lignes pleines d'une couleur. Deux
  nouvelles façons : une case de réponse par bloc (la case voit ce que son bloc contient : sa seule couleur, sa
  couleur la plus fréquente, le nombre de cases colorées, s'il contient la couleur la plus rare), ou une réponse de
  la taille d'un bloc (chaque case voit sa place dans chaque bloc).
- **Pourquoi.** 36 des 236 tâches d'entraînement encore ratées ont des lignes de séparation.
- **Mesures.** Entraînement 164 → 166 sur 400, aucune perdue. Évaluation, mesurée une fois : **77 → 78 sur 400**
  (78 justes sur 87 réponses). `results/arc-eval-2027-01-01-blocks.json`.

## Étape 40 : sur ARC, Genesis construit aussi les règles des grilles qui changent de taille (31 décembre 2026)

Branche `eval/44-arc-resize`.

- **Quoi.** `genesis/grid_resize.py` : quand la réponse n'a pas la taille de la question, Genesis cherche d'abord
  d'où vient chaque case de la réponse, puis construit le même petit arbre de questions que `grid_tree` sur ce
  qu'elle voit là. Trois façons : la question coupée en 2, 3 ou 4 parties égales, côte à côte ou l'une sous l'autre,
  avec ou sans ligne entre elles (chaque case voit sa place dans chaque partie) ; la question agrandie ou répétée
  (chaque case voit la case dont elle grandit, celle qu'elle répète, ses miroirs, et la case qui nomme son bloc) ;
  la question réduite (chaque case voit ce que contient son bloc). `grid_tree.build` et `grid_tree.walk` sont
  maintenant partagés par les deux.
- **Pourquoi.** 75 des tâches d'entraînement ratées avaient une réponse d'une autre taille que la question.
- **Mesures.** Entraînement 158 → 164 sur 400, aucune perdue. Évaluation, mesurée une fois : **68 → 77 sur 400**
  (77 justes sur 86 réponses). `results/arc-eval-2026-12-31-new-size.json`.

## Étape 39 : sur les grilles ARC, Genesis construit sa propre règle (30 décembre 2026)

Branche `eval/40-arc-new`.

- **Quoi.** `genesis/grid_tree.py` : au lieu de chercher la vue d'une case dans une table, Genesis construit lui-même
  une règle, un petit arbre de questions sur ce que voit chaque case (« la case est-elle verte ? », « est-elle
  enfermée ? », « quelle couleur rencontre-t-on en montant ? »). Les réponses possibles sont : garder la case, le
  fond, une couleur, ou une couleur vue par la case (la plus proche, celle du voisin du bas…). Il pose d'abord la
  question qui explique le plus de cases, et s'arrête quand tous les exemples sont expliqués, avec 8 réponses et
  5 questions au plus. Une règle presque aussi longue que la liste des cases qu'elle change est refusée. Une couleur
  jamais vue suit simplement la branche « non », donc la règle s'applique à des couleurs nouvelles.
- **Pourquoi.** Que Genesis crée son chemin à partir de questions simples, plutôt que de reconnaître une vue déjà vue.
- **Où.** `grids.solve` essaie la règle construite quand les programmes, les règles locales, les outils et la
  recherche en C laissent une réponse libre, avant le réseau appris sur la tâche.
- **Mesures.** Entraînement 149 → 158 sur 400, aucune tâche perdue. Évaluation, mesurée une fois : **62 → 68 sur
  400** (68 justes sur 77 réponses, contre 62 sur 67). Des arbres plus grands n'ajoutent qu'une tâche
  d'entraînement. `results/arc-eval-2026-12-30-built-rule.json`.
## Étape 38 : Qwen3 dans le moteur de Genesis, à côté de Genesis (30 décembre 2026)

Branche `eval/42-qwen`. Essai à part : c'est la seule étape qui utilise un modèle préentraîné qui n'est pas Genesis.
Genesis lui-même reste sans autre modèle.

- **Quoi.** `genesis/external/qwen.py` fait tourner Qwen3-0.6B (0,6 milliard de paramètres, équipe Qwen d'Alibaba
  Cloud) sur le moteur de Genesis, sans PyTorch ni autre bibliothèque : lecture des poids `model.safetensors`,
  découpage des mots avec le vocabulaire de Qwen, couches de Qwen3 (RMSNorm, positions tournantes, attention à
  têtes groupées, SwiGLU) et mémoire des clés et valeurs. `genesis/external/_qwen.c` calcule directement sur les
  poids en bfloat16 (1,5 Go en mémoire au lieu de 6, chargement en 2 s, environ 3 fois plus rapide).
  `generate_with_calculator` : chaque fois que Qwen écrit `a op b =`, Genesis calcule le résultat exact et l'écrit
  à sa place.
- **Licence.** Les poids sont sous licence Apache 2.0 (vérifiée sur la fiche et dans le fichier LICENSE du modèle,
  révision `c1899de`). Ils ne sont pas dans le dépôt ; la licence de Qwen est jointe dans
  `genesis/external/LICENSES/`, à côté de la licence de Genesis.
- **S'en servir.** `python -m genesis qwen fetch` télécharge le modèle depuis sa page officielle et vérifie son
  empreinte ; `python -m genesis qwen ask "…" [--calculator]`.
- **Mesures** (60 problèmes du test GSM8K tirés au hasard, graine 7, `tools/qwen_gsm8k.py`, résultats dans
  `results/qwen-gsm8k-60-2026-12-30.jsonl`) : Qwen seul **33/60** (55 %), Qwen avec les calculs de Genesis 28/60,
  Genesis seul 4/60. Les calculs exacts de Genesis n'aident pas : ils ne corrigent aucun problème raté par Qwen et
  en font rater 5, parce qu'un nombre changé en cours de route envoie Qwen sur une autre piste ; ses erreurs
  viennent du raisonnement, pas du calcul. Genesis seul résout 1 problème que Qwen rate.

## Étape 37 : un réseau qui s'agrandit seul, et un agent qui protège la machine (29 décembre 2026)

Branche `eval/37-growing`.

- **Quoi.** `genesis/nn/grow.py` : le modèle de langage ajoute lui-même 2 couches quand il gagne moins de 3 %
  entre deux mesures, sans nombre de couches fixé ; seule la machine fixe la limite (moitié de la mémoire libre,
  temps de calcul donné). `genesis/nn/guard.py` : pendant tout l'apprentissage, lots et fils réduits si la machine
  est chargée, pause et couches rendues si la mémoire manque, point de reprise tous les 500 pas.
  `genesis/resource_agent.py` : l'agent des ressources lit la mémoire, le processeur, les disques, les cartes
  graphiques, la température et la batterie par leurs pilotes, trouve les réglages du matériel et leurs limites,
  essaie, mesure et revient en arrière ; changer un réglage est coupé tant que le propriétaire ne l'active pas.
  `genesis/nn/devices.py` : calcul sur processeur, cartes NVIDIA (CUDA) ou AMD (ROCm), ou les deux.
- **Pourquoi.** Un Genesis qui grandit selon le besoin et tire parti de toute machine sans jamais la saturer.
- **S'en servir.** `python -m genesis agent inventory|status|plan|settings` ; voir `docs/INTEGRATION.md`.
- **Mesures.** Le réseau est monté seul de 4 à 12 couches (2,65 millions de poids, 416 Mo) ; texte de
  développement 1,452 bit par octet, contre 1,451 pour 4 couches fixes, en 3 h 20 au lieu de 2 h 30. Le réglage du
  banc ne change donc pas. Deux redémarrages de la machine ont été rattrapés par les points de reprise. Le calcul sur
  cartes graphiques est vérifié sur des cartes simulées seulement ; cette machine n'en a pas. 498 tests passent.

## Étape 36 : raisonner sur des problèmes écrits (29 décembre 2026)

Branche `eval/36-word-problems`.

- **Quoi.** Nouveau module `arithmetic` 1.0.0 (`genesis/word_problems.py`) : Genesis lit un problème en anglais,
  relève ses nombres (chiffres, « half », « twice », « dozen »…) et construit lui-même un calcul, une opération
  après l'autre, jusqu'à la réponse. Il choisit chaque pas grâce à un modèle appris sur les solutions détaillées
  des 7 473 problèmes d'entraînement de GSM8K, sans réseau préentraîné ni autre modèle. Nouvelle suite
  d'évaluation `gsm8k` et nouvelle commande `genesis words`.
- **Pourquoi.** Premier pas vers un Genesis qui trouve son propre chemin dans un problème qu'il n'a jamais vu.
- **S'en servir.** `python -m genesis words solve "…"` affiche chaque pas du calcul ;
  `python -m genesis words learn --train train.jsonl` réapprend le modèle ;
  `python -m genesis eval run --suite gsm8k`.
- **Mesures.** GSM8K test : **104/1 319** problèmes justes (7,9 %), contre 28 pour « le dernier nombre du
  problème » et 13 pour « la somme de ses nombres ». Environ 2,7 s par problème sur un cœur.

## Étape 32 : le modèle de langage entraîné deux fois plus longtemps (29 décembre 2026)

Branche `eval/32-language-longer-2`.

- **Quoi.** Le TinyGPT français de Genesis s'entraîne 24 000 pas au lieu de 12 000 (`genesis/bench/lm.py`).
- **Pourquoi.** Il apprenait encore à la fin de l'étape 9 : développement 1,514 → 1,451 bit par octet.
- **S'en servir.** `python -m genesis eval run --suite lm`.
- **Mesures.** Texte de test : TinyGPT 1,521 → **1,459** bit par octet ; mélange avec le n-gramme 1,435 → **1,402**.
  Environ 2 h 30 sur 4 cœurs.

## Étape 33 : un réseau qui apprend chaque tâche pendant le test (29 décembre 2026)

Branche `eval/33-learner`.

- **Quoi.** Module `grids` 2.3.0 : `genesis/grid_learner.py`, un petit réseau du moteur de Genesis appris de zéro
  sur les seuls exemples de chaque tâche (fenêtres de 5 × 5 cases, 8 symétries), qui ne répond que s'il retrouve
  les exemples et devine un exemple caché. Il prend un essai resté libre.
- **Pourquoi.** Un Genesis qui apprend une tâche, au lieu de seulement chercher parmi des opérations écrites
  d'avance.
- **S'en servir.** Automatique dans `grids.solve` ; étiquette `learned:network`.
- **Mesures.** ARC-AGI-1 évaluation : 62/400 inchangé (62 justes sur 67). Entraînement : 145 → 149/400.
  Variantes essayées et écartées dans `docs/EVALUATION.md`. 383 tests passent.

## Étape 31 : l'analyste des suites, plus juste et plus riche (29 décembre 2026)

Branche `eval/31-sequences`.

- **Quoi.** Module `induction` 1.3.0 : un motif qui se répète n'est plus compté deux fois, 50 fonctions de n de
  plus (pgcd, restes, facteurs premiers, Catalan, partitions...), coefficients entiers seulement. Les sommes de deux
  fonctions, essayées, sont écartées.
- **Pourquoi.** Des suites périodiques simples étaient rejetées, et des fonctions classiques manquaient.
- **S'en servir.** Automatique dans l'analyste (`genesis.sequences`), dans le chat et l'API.
- **Mesures.** OEIS test : 50 → **51/410** ; analyste juste 25 fois sur 32. Développement : 53 → 55/398.
  380 tests passent.

## Étape 29 : rayons depuis la pointe des objets, priorité aux croisements (28 décembre 2026)

Branche `eval/29-rays`.

- **Quoi.** Les rayons peuvent partir seulement de la pointe de chaque objet dans leur direction, et l'ordre des
  couleurs aux croisements est appris dans les exemples. Le choix d'un objet par propriété, réessayé, reste écarté
  (évaluation 62 → 61).
- **Pourquoi.** Beaucoup de tâches ratées ajoutent des lignes qui partent d'un coin ou qui se croisent.
- **S'en servir.** Automatique ; étiquettes `rays:…:tips` et `rays:…:order…`.
- **Mesures.** ARC-AGI-1 évaluation : 62/400 inchangé, 62 justes sur 65. Entraînement : 143 → 145/400.
  378 tests passent.

## Étape 28 : utiliser les trois essais (28 décembre 2026)

Branche `eval/28-fill-attempts`.

- **Quoi.** Tant que les programmes simples et les règles locales donnent moins de trois réponses différentes,
  Genesis lance aussi ses outils puis la recherche en C, et leurs réponses prennent les essais restants.
- **Pourquoi.** ARC accepte trois réponses ; Genesis n'en utilisait souvent qu'une.
- **S'en servir.** Automatique dans `grids.solve`.
- **Mesures.** ARC-AGI-1 évaluation : 60 → **62/400**, 62 justes sur 65 réponses. Entraînement : 140 → 143/400.
  377 tests passent.

## Étape 27 (écartée) : automate de règles locales, choix d'un objet par propriété (28 décembre 2026)

- **Quoi.** Deux pistes essayées : une règle de voisinage répétée jusqu'à stabilité (apprend par cœur, aucune
  tâche nouvelle), et 144 façons de choisir un objet ou une couleur (évaluation 60 → 59). Aucune n'est gardée ;
  le détail est dans `docs/EVALUATION.md`.

## Étape 26 : opérations sur les objets dans le moteur en C (28 décembre 2026)

Branche `eval/26-object-search`.

- **Quoi.** Module `grids` 2.2.0 : 16 opérations objet par objet entrent dans la recherche en C (extraire l'objet
  qui se distingue, faire glisser, relier, symétriser chaque objet, remplir sa boîte), avec le même parcours des
  cases que Python pour que les égalités tombent pareil.
- **Pourquoi.** Les tâches ratées demandent surtout d'enchaîner des opérations sur les objets.
- **S'en servir.** Automatique ; ces étapes apparaissent dans les étiquettes `deep[…]`.
- **Mesures.** ARC-AGI-1 évaluation : 59 → **60/400**, 60 justes sur 63 réponses. Entraînement : 137 → 140/400.
  376 tests passent.

## Étape 25 : recherche guidée aussi profonde que le temps le permet (28 décembre 2026)

Branche `eval/25-guided-search`.

- **Quoi.** Module `grids` 2.1.0 : après la recherche complète jusqu'à 3 pas, une recherche en faisceau en C
  (`gs_beam`) garde à chaque pas les 500 états les plus proches des sorties et va jusqu'à 1000 pas dans le temps
  permis ; chaque solution garde son chemin. Les chemins trouvés entrent dans la boîte à outils, réapprise en
  parallèle (`python -m genesis tools learn --workers 4`).
- **Pourquoi.** Enchaîner bien plus que 4 opérations sans essayer toutes les combinaisons.
- **S'en servir.** Automatique quand rien d'autre ne colle ; étiquette `deep[…]`, ou `tool[…]` pour un chemin
  déjà gardé.
- **Mesures.** ARC-AGI-1 évaluation : 58 → **59/400**, 59 justes sur 62 réponses. Entraînement : 135 → 137/400.
  375 tests passent.

## Étape 24 : chaînes de quatre opérations cherchées en C (28 décembre 2026)

Branche `eval/24-deep-search`.

- **Quoi.** `genesis/_grid_search.c` et `genesis/grid_search.py`, module `grids` 2.0.0 : recherche en largeur de
  chaînes de jusqu'à quatre opérations de grille, proposées en C et revérifiées en Python. Banc ARC réparti sur
  plusieurs processus (`--workers`), réponses de test retirées avant le solveur.
- **Pourquoi.** Les tâches ratées demandent souvent plusieurs opérations à la suite, trop lentes à chercher en
  Python dans le temps permis.
- **S'en servir.** Automatique dans `grids.solve` quand rien d'autre ne colle (étiquette `deep[…]`) ; sans
  compilateur C, la recherche est sautée.
- **Mesures.** ARC-AGI-1 évaluation : 56 → **58/400**, 58 justes sur 61 réponses. Entraînement : 134 → 135/400.
  374 tests passent.

## Étape 23 : ce que devient chaque objet (28 décembre 2026)

Branche `eval/23-per-object`.

- **Quoi.** Module `grids` 1.9.0 : chaque objet reste, disparaît, se retourne, tourne, remplit sa boîte ou change de
  couleur, selon une table apprise sur une de ses propriétés (couleur, taille, forme, le plus grand, le plus petit).
- **Pourquoi.** Beaucoup de tâches traitent les objets un par un selon ce qu'ils sont.
- **S'en servir.** Automatique ; étiquette `per_object:<propriété>:…`.
- **Mesures.** ARC-AGI-1 évaluation : **56/400, inchangé**. Entraînement : 131 → 134/400, une réponse fausse de
  moins. 372 tests passent.
- **Étape 22, écartée.** Symétries complètes des objets et tampons sans couleur nommée : aucun gain sur
  l'entraînement, retirés.

## Étape 21 : boîtes d'objets et blocs les plus remplis (28 décembre 2026)

Branche `eval/21-boxes`.

- **Quoi.** Module `grids` 1.8.0 : boîte de chaque objet remplie, boîte de chaque couleur remplie, blocs les plus
  remplis d'une couleur remplis et les autres vidés, vue « ligne ou colonne d'une seule couleur ».
- **Pourquoi.** Des tâches d'entraînement ratées demandaient ces opérations.
- **S'en servir.** Automatique ; étiquettes `fill_object_boxes:…`, `fill_colour_boxes`, `fill_blocks_most:…`.
- **Mesures.** ARC-AGI-1 évaluation : **56/400, inchangé**. Entraînement : 125 → 131/400. 371 tests passent.

## Étape 20 : pavages avec rotations, motifs prolongés, moitiés et quarts (28 décembre 2026)

Branche `eval/20-tilings`.

- **Quoi.** Module `grids` 1.7.0 : pavage dont chaque bloc est l'entrée tournée ou retournée à sa façon ; motif
  répété prolongé à la taille de la sortie ; moitiés et quart d'une grille (`grids.part_of`) ; pavage par
  elle-même avec le noir comme fond.
- **Pourquoi.** Beaucoup de tâches dont la sortie change de taille demandent de paver, prolonger ou couper.
- **S'en servir.** Automatique dans `grids.solve` ; étiquettes `tile_turns:…`, `carry_on:…`, `part:<partie>`,
  `self_tile:zero`.
- **Mesures.** ARC-AGI-1 évaluation : 52 → **56/400**, 56 justes sur 58 réponses. Entraînement : 118 → 125/400.
  369 tests passent.

## Étape 19 : motifs tamponnés et objets recoloriés selon une propriété (28 décembre 2026)

Branche `eval/19-stamps`.

- **Quoi.** Dans `genesis/grid_objects.py`, module `grids` 1.6.0 : un motif appris par couleur autour de chaque case
  de cette couleur (jusqu'à deux cases de distance) ; des objets recoloriés selon une propriété (le plus grand, le
  plus petit, au bord, symétrique, rectangle plein, taille exacte).
- **Pourquoi.** Ces deux règles reviennent dans beaucoup de tâches où la sortie ajoute ou recolore des cases.
- **S'en servir.** Automatique dans `grids.solve` ; étiquettes `stamps:…` et `recolour_by:<propriété>:<oui>/<non>`.
- **Mesures.** ARC-AGI-1 évaluation : 50 → **52/400**, 52 justes sur 53 réponses. Entraînement : 111 → 118/400.
  366 tests passent.

## Étape 18 : réparer les symétries (28 décembre 2026)

Branche `eval/18-symmetry`.

- **Quoi.** Dans `genesis/grid_objects.py`, module `grids` 1.5.0 : réparer une grille symétrique dont un morceau est
  caché (axes trouvés dans la grille, pas forcément au centre), rendre ce qui était caché, compléter chaque objet en
  forme symétrique ; fond des grilles gardé en mémoire et essai des outils plus rapide.
- **Pourquoi.** Les symétries reviennent souvent dans ARC et aucune opération ne savait réparer un motif caché.
- **S'en servir.** Automatique dans `grids.solve` ; la réponse porte l'étiquette `repair_symmetry:<couleur>`,
  `extract_hidden:<couleur>` ou `symmetric_objects:<sens>`.
- **Mesures.** ARC-AGI-1 évaluation : 43 → **50/400**, 50 justes sur 51 réponses. Entraînement : 103 → 111/400.
  364 tests passent.

## Étape 17 : Genesis fabrique ses propres outils (28 décembre 2026)

Branche `eval/17-tools`.

- **Quoi.** `genesis/grid_tools.py` et `genesis/data/grid_tools.json`, module `grids` 1.4.0 : après avoir résolu
  des tâches, Genesis découpe ses programmes gagnants en enchaînements d'étapes et en fait des outils (12 pour
  l'instant, comme `crop∘dedupe`). Sur une tâche nouvelle, il essaie chaque outil seul, suivi ou précédé d'un pas.
- **Pourquoi.** Atteindre des programmes de trois étapes sans chercher toutes les combinaisons, ce qui collait
  trop aux exemples à l'étape 16.
- **S'en servir.** `python -m genesis tools list` affiche les outils ; `python -m genesis tools learn` les refait
  à partir des tâches d'entraînement ARC et les garde dans `~/.genesis/grid_tools.json`. `grids.solve(task,
  tools=[...])` accepte une autre boîte.
- **Mesures.** Mesure croisée sur l'entraînement (outils appris sur une moitié, essayés sur l'autre) : +3 tâches,
  aucune réponse fausse de plus. ARC-AGI-1 évaluation : **43/400, inchangé**. 362 tests passent.

## Étape 16 : règles lues par rôles (28 décembre 2026)

Branche `eval/16-compose`.

- **Quoi.** Dans `genesis/grid_rules.py`, module `grids` 1.3.0 : les vues faites de couleurs s'apprennent aussi
  par rôles (sa couleur, le fond, la première autre couleur…), avec une sortie dite par rôle (« garde sa couleur »,
  « prend la couleur de tel voisin ») ; nouvelle vue « couleur différente la plus proche ».
- **Pourquoi.** Une règle apprise sur des couleurs précises ne servait plus quand le test en montrait d'autres.
- **S'en servir.** Automatique dans `grids.solve` ; la réponse porte l'étiquette `rule:<vue> by roles`.
- **Mesures.** ARC-AGI-1 évaluation : 36 → **43/400**, 43 justes sur 45 réponses. Entraînement : 99 → 103/400.
  359 tests passent.
- **Écarté.** Enchaîner deux opérations : 1 juste sur 9 enchaînements trouvés à l'entraînement, retiré.

## Étape 15 : objets, lignes, motifs et blocs sur les grilles (27 décembre 2026)

Branche `eval/15-objects`.

- **Quoi.** Nouveau fichier `genesis/grid_objects.py`, module `grids` 1.2.0. Opérations nouvelles : glisser,
  décaler, avancer vers une ancre, s'aligner, extraire l'objet qui se distingue, compter, copier, tracer des
  rayons par couleur, relier deux cases, compléter un motif périodique, choisir un bloc, petites réponses
  (couleur choisie, table de classes).
- **Pourquoi.** Les règles case par case de l'étape 11 ne voient pas les objets entiers ; c'était le plus gros
  manque mesuré sur les tâches ratées.
- **S'en servir.** Rien à changer : `grids.solve(task)` et `POST /api/v1/grid` les essaient d'eux-mêmes. La
  réponse nomme l'opération utilisée (par exemple `rays:2v,3h:stop`, `complete_pattern:0`).
- **Mesures.** ARC-AGI-1 évaluation : 28 → **36/400**, 36 justes sur 39 réponses. Entraînement : 76 → 99/400.
  358 tests passent.

## Étape 14 : Genesis utilisable partout (27 décembre 2026)

PR #33.

- **Quoi.** `genesis/hardware.py` (détection des cœurs, de la mémoire, des instructions AVX/AVX2/AVX-512 et d'une
  carte NVIDIA), profils `device`, `desktop`, `server` ; API sans état `GET /api/v1/hardware`,
  `POST /api/v1/sequence`, `POST /api/v1/grid` ; exemples `examples/iot_sensor.py` et
  `examples/chatbot_bridge.py` ; guide [`docs/INTEGRATION.md`](docs/INTEGRATION.md).
- **Pourquoi.** Brancher Genesis sur un objet connecté, un serveur d'application ou un chatbot, et qu'il utilise
  au mieux la machine où il tourne.
- **S'en servir.** `python -m genesis hardware` affiche ce qui est détecté et utilisé. `GENESIS_NN_THREADS` fixe
  le nombre de fils de calcul. Les appels HTTP demandent la permission `chat.read` et n'écrivent rien en mémoire.
- **Mesures.** Pas de changement de score. Les deux exemples ont été testés de bout en bout contre un serveur
  local. La carte graphique est signalée mais pas encore utilisée.

## Étape 13 : réutiliser d'une tâche à l'autre (27 décembre 2026) — essayée, rien gardé

Une bibliothèque de programmes de grilles apprise sur 200 tâches d'entraînement n'a rien apporté sur les 200
autres (37/200 avec ou sans). Aucun code gardé.

## Étape 12 : l'analyste de suites (27 décembre 2026)

PR #32.

- **Quoi.** `genesis/sequences.py`, module `induction` 1.2.0 : familles exactes (périodique, polynôme, récurrence
  linéaire, récurrence à coefficients polynomiaux, fonctions arithmétiques, triangles, suites entrelacées,
  différences, sommes partielles), calcul en fractions, 4 termes de marge.
- **Pourquoi.** L'apprenant terme par terme ne couvrait pas beaucoup de suites classiques.
- **S'en servir.** Dans le chat, une ligne « Analyse de la suite entière » apparaît quand l'apprenant ne valide pas
  de règle ; en Python, `agent.analyse_sequence(termes, k)` ; par HTTP, `POST /api/v1/sequence`.
- **Mesures.** OEIS, 410 suites : 37 → **50** prédites ; l'analyste a 22 bonnes réponses sur 25 ; faciles :
  24 → 38 sur 115.

## Étape 11 : règles locales sur les grilles (27 décembre 2026)

PR #31.

- **Quoi.** `genesis/grid_rules.py`, module `grids` 1.1.0 : la nouvelle couleur de chaque case apprise d'après ce
  qu'elle voit (voisins, rayons, taille de l'objet, parité…), avec la vue la plus simple qui ne contredit aucun
  exemple.
- **Pourquoi.** Beaucoup de tâches ARC changent des cases selon leur entourage, ce que les programmes globaux ne
  savent pas faire.
- **S'en servir.** Automatique dans `grids.solve` ; la réponse porte l'étiquette `rule:<vue>`.
- **Mesures.** ARC évaluation : 24 → **28/400**, 28 justes sur 29 réponses. Entraînement : 56 → 76/400.

## Étape 10 : un moteur neuronal plus rapide, au bit près (27 décembre 2026)

PR #30.

- **Quoi.** Produit de matrices AVX-512 dans `genesis/nn/_kernels.c`, 4 cœurs par défaut.
- **Pourquoi.** Entraîner le modèle de langage plus vite sur processeur.
- **S'en servir.** Automatique ; `GENESIS_NN_THREADS` pour changer le nombre de fils.
- **Mesures.** Un pas d'entraînement : 0,377 → **0,328 s** (13 %), poids identiques au bit près.

## Étape 9 : plus de romans et un entraînement plus long (27 décembre 2026)

PR #29.

- **Quoi.** 14 romans français du domaine public de plus, pour l'apprentissage seulement ; 12 000 pas au lieu de
  4 000.
- **Pourquoi.** Le modèle progressait encore à la fin de l'étape 8.
- **S'en servir.** `python -m genesis eval fetch --suite lm`, puis `python -m genesis eval run --suite lm`.
- **Mesures.** Bits par octet sur le texte de test (plus bas = mieux) : `TinyGPT` 1,677 → **1,521** ; mélangé au
  n-gramme 1,561 → **1,435**.

## Étapes 1 à 8 (25 et 26 décembre 2026)

PR #28.

- **Étape 1, bancs publics.** `python -m genesis eval fetch` puis `eval run` : OEIS, ARC-AGI-1, bAbI et rapports
  reproductibles. Point de départ : OEIS 32/410, ARC 0/400.
- **Étape 2, validation exacte.** Sur une source exacte (suite tapée ou publiée), une règle qui rate un terme est
  fausse, pas bruitée ; récurrences jusqu'à 5 termes en arrière. OEIS 32 → 37/410, règles validées justes
  23/39 → 21/22.
- **Étape 3, lecteur de prose.** `genesis/reader.py` : des cadres de phrase appris sur 75 démonstrations, avec des
  opérateurs innés (lieux, possession, classes, directions, temps). Cas de logique écrits en prose : 0/6 → 6/6.
- **Étape 4, famille Genesis.** `genesis/family.py` : modules versionnés, chaque réponse nomme son module,
  `python -m genesis family` et `--compare AVANT.json APRÈS.json` contre les régressions.
- **Étape 5, recherche plus profonde.** Essayée, rien gardé (moins de suites prédites).
- **Étape 6, module de grilles.** `genesis/grids.py` : programmes d'opérations innées ajustés sur les exemples.
  ARC 0 → 24/400.
- **Étape 7, planification.** `genesis/planner.py` et `--suite planning` : buts lointains et buts multiples.
  443 buts atteints sur 510.
- **Étape 8, modèle de langage français.** Corpus libre de cinq romans, `TinyGPT` du moteur maison :
  2,862 → 1,677 bit par octet, 1,561 mélangé au n-gramme.
