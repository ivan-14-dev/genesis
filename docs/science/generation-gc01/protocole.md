# GC-01 — générer une réponse à partir d'une preuve

Registre prospectif interne du 29 novembre 2026, avant entraînement ou mesure.
Le résultat recherché est un mode expérimental local, pas une certification d'IA générale.

**Hypothèses.** (1) À partir d'exemples annotés par l'auteur d'une leçon, recombiner
deux fragments de question compatibles doit transférer à des formulations complètes
non démontrées. Les relations et les entités doivent pouvoir changer sans modifier
le programme. (2) Un TinyGPT natif peut apprendre à émettre une phrase française
mot par mot à partir du type de réponse, du nombre de preuves et du style demandé.
Les valeurs et références sont liées après décodage au résultat du raisonnement ;
le modèle ne doit ni inventer un fait ni décider seul si une preuve est suffisante.

**Intervention et témoins.** Conserver l'extracteur et le parcours de R-02. Apprendre
les plans des questions sur un petit graphe et une réponse, la coupure de la question
en deux fragments étant donnée. Comparer les questions entières sans recombinaison,
R-02 gelé et le système composé. Pour la production, comparer le même TinyGPT avant
et après optimisation, sans forcer le mot suivant ; n'afficher une génération que si
son énoncé complet, ses emplacements et l'ordre de ses citations sont compatibles
avec la preuve et le style. Compter une génération rejetée comme un échec, pas une réussite.

**Données.** Uniquement des démonstrations fictives écrites ici. Aucun document
personnel, modèle distant, base de production, question de réserve ou rejeu R-01/R-02
ne sert à l'optimisation. Le générateur ne voit ni les noms ni les valeurs. Réserver
24 paires d'histoires (8 colis, 8 trajets, 8 d'une leçon utilisateur sur d'autres
relations), entités distinctes de celles des démonstrations et questions issues
de croisements non vus dans les leçons. Pour chaque paire permuter un maillon,
vérifier les deux conclusions et les sources exactes, en style bref et expliqué.
Tester chaque groupe aussi avec un maillon manquant, un conflit, une clause non
comprise et une question hors couverture. Garder les anciennes formulations et les
deux paraphrases R-02 comme diagnostics historiques séparés. Une leçon d'un autre
domaine est une adaptation supervisée, pas de la découverte sans exemples.

**Seuils.** Au moins 20/24 paires inédites justes, avec preuve et production acceptée
dans les deux styles. Zéro affirmation sur les 96 cas négatifs ; mesurer aussi le bon
motif. Aucun gain attribué au réseau pour une opération fournie par le programme.
Les 24 paires partagent quelques constructions : elles ne représentent pas 24 domaines.

**Budget.** Linux, processus séquentiels, un thread et 512 Mio d'espace virtuel,
120 secondes par commande. Un entraînement TinyGPT de graine 43, au plus 800 mises à
jour, lots de quatre, dimension 24, une couche. Pas de réglage sur la réserve.
Conserver poids, entrées, sorties brutes, empreintes, consommation et échecs.
Option terminal explicite ; pas d'activation dans le chat, de service ou de tâche de fond.
