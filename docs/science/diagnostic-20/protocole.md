# D20 : mémorisation, perturbations et transfert

Étude hors ligne sur des textes français originaux. Point de départ : poids
`common-01/reasoned`, SHA-256 `3da0ad5ee81abd75edfc40215283fb83482cd8ed2c3257e7206a371fe42483ff`.
Le moteur actif, sa mémoire, la taille et la fenêtre du Transformer sont inchangés.

1. Répéter 20 exemples : dix trajets, deux questions par trajet, ordre des
   champs équilibré. Faire 840 mises à jour de quatre exemples depuis le parent,
   sans rejeu : c'est un **contrôle de mémorisation**, pas une méthode de livraison.
   Comparer génération exacte et prédiction du prochain token en donnant le
   préfixe correct, distinguer la première erreur et le token de fin. Regrouper
   les prompts *réellement vus par le réseau* pour détecter les cibles incompatibles.
2. À poids fixes, changer un seul élément : question reformulée, valeur changée,
   ligne cible retirée ou ordre des lignes inversé. Noter les succès par variante
   et les paires dont les deux sorties sont justes. Les perturbations sont du
   développement, pas une réserve finale.
3. Si l'encodage confond des entrées, conserver l'identité lexicale des termes
   récurrents dans les documents d'entraînement ; si les sorties sont sensibles
   aux formulations ou aux omissions, entraîner aussi sur des contrastes. Comparer
   les deux interventions séparément puis ensemble, depuis les mêmes poids,
   graine, 840 mises à jour, exemples anciens rejoués dans chaque lot. Comparer
   sur les anciens exercices de développement (consignes **et** preuves). Le
   bras combiné est le candidat désigné avant l'évaluation finale, pas le meilleur
   choisi a posteriori.
4. `reserve.jsonl` est un test neuf, distinct de Common-01 : quatre domaines
   extérieurs aux trajets et aux sources d'apprentissage, cinq familles de tâches.
   Pas de réglage sur ces textes ; ne les donner qu'au programme d'évaluation,
   après publication des empreintes de poids. Comparer au chat par défaut, au
   rédacteur livré, au modèle parent et à la recherche lexicale. Même notation
   stricte que Common-01. Pour envisager une promotion : dépasser le meilleur
   témoin sur deux familles, aucune famille en recul, pas plus de réponses
   non étayées que le témoin le plus prudent, aucun cas réussi par le rédacteur
   ou par le parent perdu, ni perte d'acquis sur les anciens exercices.
   Un passage du seuil ne constitue pas un déploiement.

Linux, un thread et au plus 512 Mio d'espace d'adressage par processus. Exécuter
les apprentissages en série ; les commandes écrivent dans des chemins nouveaux.

## Résultat de mémorisation

`GENESIS_NN_BACKEND=c python -m tools.diagnostic_fit --out runs/d20-fit`.
Sur les 20 questions, la génération passe de **0 à 10 réponses exactes**.
Le réseau ne distingue que **deux** entrées : une par question, quel que soit
l'ordre des champs et quelles que soient les villes. Le codec remplace les
termes rares, y compris les deux noms de champs, par leur adresse locale.
Chaque entrée admet alors deux cibles supervisées incompatibles, à égalité :
10/20 est le plafond pour reproduire les séquences de tokens de référence.
Le candidat atteint ce plafond et prédit la fin correcte **20/20** quand on lui
donne la bonne valeur. Augmenter le nombre de mises à jour ne restaure pas
l'information supprimée. Ce résultat porte sur ces trajets, pas sur toutes les
erreurs de Common-01. Sorties et cibles exactes : `fit/fit.json`.

Empreinte SHA-256 du nouveau test, fixée avant la correction :
`91f0993f56eb0cbcab88bc7b8645560a2419d8ad62b7205a3d9f246075242d8c`.

## Perturbations à poids fixes

`python -m tools.diagnostic_contrast --out runs/d20-contrastes.json`.
Avec les poids de mémorisation, les réussites passent de 10/20 à 5/20 en
reformulant et restent à 10/20 en remplaçant seulement la ville demandée. Mais
**aucune des 20 paires** n'est juste dans les deux ordres de lignes, même si
chaque ordre pris isolément donne 10/20. Le réseau choisit une position ; la
table de copie restitue la ville qui se trouve à cette position. Il ne s'abstient
correctement dans aucun des 20 cas où la ligne demandée est retirée. Le parent
non adapté ne réussit aucun de ces exercices. Voir `contrasts.json`.
