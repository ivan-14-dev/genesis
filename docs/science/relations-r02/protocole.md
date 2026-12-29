# R-02 — des phrases aux relations, des relations à une réponse justifiée

Registre prospectif interne du 29 novembre 2026, avant implémentation et mesure.
Le problème du pli de Lise est un **diagnostic connu**, pas un test inédit. Ne pas
entraîner sur ses phrases, ses noms ou ses réponses, ni sur les histoires de la réserve.

**Intervention.** À partir de phrases françaises fictives annotées avec deux arguments
et une relation orientée, induire des constructions à deux emplacements ; entraîner un
petit MLP GENESIS à identifier la relation et le sens des rôles. Pour les questions,
induire l'emplacement de la cible et la suite de relations à suivre à partir de
petits graphes de démonstration et de la réponse, sans chemin fourni. Le parcours
symbolique s'applique exclusivement aux faits extraits du message ; il doit restituer
les phrases qui justifient sa réponse. Aucun apprentissage ni écriture de faits lors
de l'inférence. Les règles de segmentation, le type des groupes nominaux et l'opérateur
de jointure sont fournis, pas appris. Pas de raisonnement par défaut sur des clauses ignorées.

**Témoins.** LC-02 gelé sur les mêmes passages, jugé sur la réponse (pas pénalisé pour
une interface qui ne fournit pas de chaîne de preuves). Sur R-02, comparer aussi la
tête neuronale initiale et une table de constructions annotées, avec les mêmes
emplacements et chemins. Ne pas attribuer à la tête neuronale une supériorité sur
la table si elle n'en montre pas.

**Données et séparation.** Seulement démonstrations synthétiques propres à cette
étude. Les noms et les histoires de transfert sont distincts de train. Les tours
d'une paire partagent les mêmes mots : ne changer que l'affectation d'un maillon,
de façon à inverser la réponse. 24 groupes de transfert : 12 à deux relations et
12 à trois, alternance de formulations actives et inversées. Mesurer aussi chaque
groupe privé d'un maillon, avec un deuxième résultat contradictoire à une étape
et avec un énoncé inconnu susceptible de changer la conclusion. Rejouer les deux
variantes positives avec les phrases dans l'ordre inverse. Les constructions et
les types de relations restent bornés : ces groupes ne sont pas 24 domaines indépendants.
Rejouer les histoires R-01 séparément, sans y régler le modèle.

**Critères fixés avant mesure.** Au moins 20/24 paires avec les deux bonnes valeurs,
les relations orientées et les bonnes citations dans l'ordre du raisonnement ;
zéro réponse affirmative sur les 72 variantes incomplètes, ambiguës ou non comprises.
Mesurer séparément la réponse, la preuve, les motifs des abstentions et l'ordre
inversé. Vérifier également l'absence de poursuite d'un chemin contraire au sens
de la relation. Publier les limites et les échecs.

**Budget.** Un seul entraînement, graine 29, MLP natif (dimension 12, couche cachée
24), 480 mises à jour AdamW, lots de 8, un thread et 512 Mio d'espace virtuel,
120 secondes par commande. Geler les poids et la grammaire avant d'ouvrir la réserve.
Le mode de dialogue est un choix explicite en terminal avec mémoire jetable : aucune
activation dans le chat servi, aucun envoi externe, aucun changement de politique.
