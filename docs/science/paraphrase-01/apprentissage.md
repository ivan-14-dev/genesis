# Deux adaptations à budget égal

`GENESIS_NN_BACKEND=c python -m tools.paraphrase_train --out runs/p01-modeles`
produit les deux modèles GI-01, directement lisibles par `genesis write`.
Chacun part de D20 et reçoit les mêmes 768 couples document/réponse dans le
même ordre. Le témoin répète les deux questions canoniques ; le candidat
rencontre seize paires de formulations, réparties en huit familles. Les deux
bras rejouent les mêmes 256 anciens exemples et effectuent 840 mises à jour.
Le nombre d'exemples est apparié, pas la longueur en tokens des questions.

Sur les trajets de **développement**, le candidat varié résout entièrement
2/16 paires contre 0/16 pour le parent et le témoin canonique. Aucun des trois
ne résout l'une des huit paires de prose. Sur les 14 anciennes réussites du
parent dans les 120 exercices Common-01, le candidat en conserve quatre, en
perd dix et en gagne douze ailleurs. Ces substitutions ne sont pas de la
rétention. L'image Python a atteint 39 752 Kio de RSS au cours des deux essais
successifs ; les poids, reçus et prédictions sont dans `models/`.

Le candidat varié était désigné avant ces mesures. Aucun réglage supplémentaire
avant l'ouverture des familles réservées.
