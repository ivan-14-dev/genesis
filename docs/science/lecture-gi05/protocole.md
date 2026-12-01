# GI-05 — retrouver l'extrait qui explique le retard demandé

Protocole prospectif interne après GI-04R, avant apprentissage. Le GPT ne
résolvait aucune paire de lecture sur la dernière réserve. Hypothèse : noter
des passages entiers par rapport à l'événement demandé transférera mieux que
produire la cause jeton par jeton. Il s'agit d'extraction en français, pas de
raisonnement causal général. Aucun modèle actif remplacé.

**Intervention.** Un petit classifieur neuronal natif, entraîné uniquement sur
des notes originales inventées avec deux événements, leurs motifs, des ordres
et longueurs différents, et des notes incomplètes. Le programme propose des
groupes commençant par un déterminant, repère un terme partagé avec la question
et conserve les positions originales. Le réseau choisit ou s'abstient ; la
réponse est le texte source, jamais une explication fabriquée. Seuils fixés
avant entraînement : probabilité ≥ 0,65 ; écart ≥ 0,08 au deuxième passage.

**Comparaison.** Même réserve pour le GPT GI-04 gelé, un témoin de proximité
sans poids appris et le lecteur. Douze groupes nouveaux, rédigés séparément
sans gabarits de train ni sorties. Pour chaque groupe interroger les **deux**
événements avant et après permutation des deux causes. Compter l'exactitude
par réponse et exiger les quatre réponses correctes pour réussir le groupe.
Le lecteur doit aussi restituer les positions exactes. Douze contrôles sans
réponse (cible absente, ambiguë/répétée ou motif non fourni). Seuils : ≥ 8/12
groupes nouveaux, ≥ 10/12 abstentions, et plus de groupes que le témoin de
proximité. Rejouer séparément les douze anciens groupes GI-04, déjà connus.

**Budget.** Un apprentissage (graine 107, ≤ 1 200 mises à jour), un thread,
512 Mio d'espace virtuel, 180 s par commande. Pas d'ajustement à la réserve.
Conserver poids, entrées et prédictions horodatées par le commit et hachées.
Pas de données d'utilisateur, de réseau à l'inférence ni d'activation dans le chat.
