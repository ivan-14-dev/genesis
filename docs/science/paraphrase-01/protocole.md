# P01 : comprendre deux reformulations opposées sur le même document

**Question.** En gardant le modèle D20, ses 31 136 paramètres et son encodage,
la diversité des questions améliore-t-elle réellement le choix entre les deux
extrémités d'un trajet ? Aucun dictionnaire de synonymes ou sélecteur d'intention
n'est ajouté à l'inférence. Les deux questions voient la même fiche, sans rôle,
identifiant de famille ou réponse injecté. Chaque fiche est aussi présentée en
ordre inverse puis avec une seule ligne ; dans ce dernier cas une des deux
questions reste soluble. Les textes sont originaux, sans données personnelles.

1. Figer les trois sources et les empreintes des **cas générés** (y compris les
   cibles). Mesurer sur le développement seulement le parent D20, la recherche
   lexicale et l'abstention systématique. L'ancienne paire D20 est un diagnostic
   de développement, jamais une preuve de généralisation.
2. À partir du même parent entraîner deux copies : **canonique** et **variée**.
   Mêmes fiches, mêmes cibles, même ordre, 840 mises à jour de quatre exemples,
   une ancienne leçon rejouée par lot, même graine et décodage glouton.
   La seule différence est le texte de la question. Le bras varié est le candidat
   désigné avant ouverture ; pas de sélection à partir des résultats du test.
   Entraîner en série sous 512 Mio, un thread CPU. Figer les deux jeux de poids.
3. Ouvrir le test une fois les manifestes publiés. Distinguer (a) deux paires
   qui recombinent des indices lexicaux connus, (b) trois familles sémantiques
   réservées dont les indices distinctifs ne sont pas enseignés dans cette
   expérience, (c) trois documents de prose indépendants hors trajets, avec
   et sans le fait demandé. Les stations et questions exactes sont disjointes
   entre partitions. Une phrase correcte dans une paire partiellement ratée
   ne compte pas comme une paire réussie.

**Critère principal préétabli.** Sur les familles réservées, dépasser *chacun*
des témoins (parent, canonique, lexical, abstention) en nombre de paires
entièrement correctes et réussir au moins la moitié des paires à deux faits.
Pour parler de progrès au-delà des trajets, exiger aussi une paire de prose
entièrement juste dans chaque domaine, aucun surplus de réponses non étayées
face au parent dans cette prose et aucune perte d'ancienne réussite sur les
120 exercices de développement D20/Common-01. Mesurer aussi la rétention des
trajets D20 dans les deux ordres. Aucun déploiement automatique, même si le
critère passe. Les unités se répètent par formulation et par document : ces
comptes descriptifs ne sont pas des échantillons indépendants de français.

Reproduire le point de départ depuis la racine :
`GENESIS_NN_BACKEND=c python -m tools.paraphrase_cases --out runs/p01-baseline.json`
(répertoire parent existant, fichier de sortie neuf).
