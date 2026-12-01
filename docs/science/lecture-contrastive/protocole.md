# LC-01 — suivre la cible demandée, sans sélectionner la réponse par une règle métier

Registre prospectif interne du 29 novembre 2026, écrit avant implémentation et mesure.
Il ne s'agit pas d'une évaluation indépendante. Le chat et ses modèles signés restent inchangés.

**Question.** Un petit TinyGPT peut-il choisir le bon passage et y copier le bon mot quand
seule la question change ? Les deux passages sont fournis séparément par l'utilisateur.
La sortie est **extractive**, pas une rédaction libre. La représentation indique pour
chaque mot sa présence dans la question et dans l'autre passage ; ce biais d'architecture
ne fournit ni le rôle des mots, ni le numéro du passage correct, ni la position à copier.
Une tête apprend si un passage répond, une autre quelle position lire. Si aucune source
ou plusieurs sources sont retenues, demander une précision avec une phrase fixe.

**Comparaison.** Même TinyGPT neuf dans les deux bras (dim. 16, une couche, deux têtes,
MLP ×2, fenêtre 64, graine 17), mêmes scènes, supervision, nombre de questions, mises
à jour et taux de base 0,003 (AdamW, décroissance cosinus). Témoin : questions mélangées,
pertes de sélection et de copie. Candidat : les deux questions de la scène et la question
ambiguë restent ensemble ; pour une cible unique, ajouter une perte logistique qui pénalise
le passage concurrent s'il obtient un meilleur score. Le groupement et la perte changent
ensemble : pas d'attribution causale à un seul des deux. Mesurer aussi le réseau initial.

**Données autorisées.** Uniquement textes fictifs créés pour cette étude et exemples
couleur/forme synthétiques du curriculum historique. 96 scènes d'entraînement badges et
horaires, deux entités et deux valeurs distinctes. Alterner ordre des faits, formulations
et sens de lecture (chercher la valeur ou retrouver l'entité). À chaque scène : deux
questions aux réponses différentes et une question sans cible unique. Huit époques,
un lot par scène et une question historique de **train** en répétition par lot. Les deux
bras reçoivent exactement les mêmes répétitions. Ni lecture de mémoire personnelle, ni
téléchargement, ni entraînement sur la validation ; aucun exemple historique de test utilisé.

**Réserve.** Après gel des deux poids seulement : 100 nouvelles scènes (50 dossiers,
50 mesures), noms, valeurs et formulations propres à la réserve. Les membres d'une
scène ne sont pas indépendants ; plusieurs scènes utilisent les mêmes gabarits.
Inverser aussi les deux passages des mêmes scènes comme diagnostic, sans doubler
l'effectif primaire. Réutiliser les 19 questions de validation couleur/forme pour la
rétention, pas comme preuve de transfert. Elles restent attribuées au curriculum
historique ; normaliser ici seulement le point final d'une réponse d'un mot.

**Décision fixée avant mesure.** Sur la réserve, au moins 80/100 scènes avec **les deux
sources et les deux réponses** exactes, au moins 90/100 clarifications sur les questions
ambiguës, et aucune des 18 réponses historiques auparavant correctes perdue. Rapporter
sélection seule, réponse avec la vraie source donnée (diagnostic seulement), réponse de
bout en bout et faux refus sur questions précises. Ne revendiquer de gain contrastif que
si le candidat dépasse le témoin sur les paires et ne perd pas en rétention. Aucun score
n'autorise une activation, un redémarrage du pilote ou une affirmation de compréhension ouverte.

**Budget.** Un bras à la fois, un thread numérique, un processus Linux plafonné à
512 Mio d'espace virtuel, au plus 300 s pour la comparaison. Une seule ouverture
de la réserve pour ce protocole ; aucun ajustement sur ses résultats.
