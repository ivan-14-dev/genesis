# LC-02 — apprendre quel mot de la question désigne le passage

**Registre interne du 29 novembre 2026, après LC-01, avant le code et la nouvelle
réserve.** LC-01 copie 200/200 mots si on lui donne le passage, mais réussit seulement
52/100 paires. Ne pas modifier ce checkpoint ni régler un seuil sur ces 100 scènes.

**Intervention.** Conserver la tête de copie de LC-01 et le trajet à un passage. Sur
deux passages, comparer les mots des deux consignes d'une paire **d'entraînement** :
le mot qui change est un exemple de cible. Apprendre un petit classifieur de mots
(MLP natif, graine 17) sur ces seuls exemples. Entrées : dans combien des passages
apparaît le mot, et est-il fréquent dans les questions de plusieurs scènes de train
(au moins quatre scènes distinctes) ? Aucun accès aux noms de la réserve, aucune
liste de noms propres, aucune règle sur les majuscules ou les chiffres. À l'inférence,
la seconde question et sa réponse ne sont jamais fournies. Demander une précision
si les mots désignés n'identifient pas un seul passage. Cette liaison par égalité
est programmée ; la désignation du mot est apprise.

Seuls les mots présents dans au moins un passage peuvent servir d'ancre de copie.
Contrôle d'attribution supplémentaire, sans poids de sélection : prendre tous les
mots non fréquents qui apparaissent dans un passage, puis utiliser la même copie.
Une égalité avec cette règle simple ne démontrera pas de supériorité du classifieur.

**Témoins.** Sur exactement les mêmes entrées inédites : lecteur LC-01 à questions
mélangées gelé, lecteur LC-01 contrastif gelé, et nouveau lecteur. Même copie pour
les deux derniers. Rapporter séparément les coûts : le nouveau reçoit une supervision
intermédiaire déduite des paires et possède des paramètres supplémentaires. Sur une
seule source il ne change rien au lecteur contrastif : retester la rétention mais
ne pas attribuer une ancienne compétence à la nouvelle tête.

**Données et budget.** Utiliser les 96 scènes fictives de train LC-01 seulement. Une
observation par mot distinct de chaque question précise ; une cible si le mot est
absent de la question opposée. Budget fixe : 240 mises à jour AdamW, lots équilibrés
de huit mots, LR 0,01, un thread et 512 Mio d'espace virtuel. Aucun réglage après
mesure. Écrire et hacher les poids et le vocabulaire avant de construire la réserve.

**Mesure.** 100 scènes d'une autre réserve (50 bibliothèque, 50 atelier), entités et
valeurs fictives en lettres sans identifiants numériques, nouvelles formulations,
ordre des passages et sens de la question alternés. Un cas ambigu par scène :
aucune cible, les deux cibles, ou une cible absente. Mesurer les deux réponses avec
leurs sources, les clarifications, la copie avec source donnée, l'inversion des
passages et les 19 questions historiques. Même seuil : au moins 80/100 paires,
90/100 clarifications et 18/18 anciennes réussites. Exiger aussi un meilleur
nombre de paires que **les deux** témoins sur cette réserve pour parler de gain.
Les gabarits et structures sont partagés, les scènes ne constituent pas 100 métiers.

**Épreuve de limite annoncée.** Sur les mêmes 100 scènes, ajouter un mot inédit au
premier passage et demander explicitement de **ne pas** le prendre en compte dans
chaque question. Mesurer les paires séparément, sans les compter comme 100 nouvelles
scènes indépendantes. Ne pas conclure à une compréhension des consignes négatives,
ni déployer dans le chat, même si le seuil primaire est dépassé. La réserve LC-01
n'est pas utilisée pour choisir ou évaluer ce nouveau modèle.
