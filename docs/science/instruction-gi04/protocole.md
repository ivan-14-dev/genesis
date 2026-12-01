# GI-04 — paraphrases et révision des acquis, à budget égal

Protocole prospectif interne après GI-03, avant préparation des nouvelles
réserves et avant apprentissage. Question : un seul rédacteur peut-il répondre
à des formulations inédites en lecture et en Python, sans oublier les tâches
antérieures ? Hypothèses distinctes : varier la langue améliore le transfert ;
remplacer un quart du lot par des exemples anciens améliore la rétention sans
annuler ce transfert. Aucun modèle n'est promu sur ces seules mesures.

**Conditions.** Témoin parent GI-01, candidat historique GI-03 (deux tâches,
peu de formulations), deux adaptations neuves partant du même GI-01 : `varie`
(quatre exemples variés) et `revision` (les mêmes trois premiers tirages variés
à chaque mise à jour ; le quatrième est remplacé par un ancien exemple).
Révision uniquement sur le **train** synthétique GI-01 ; jamais sur une réserve.
Même architecture/tokenizer, 1 152 mises à jour de quatre, même initialisation
et graine 79. Une seule exécution de conception par condition, en série, un
thread numérique, espace virtuel ≤ 512 Mio, ≤ 180 s par commande. Aucune
ressource en ligne, conversation réelle ni donnée privée.

**Nouvelles formulations.** Faire écrire la réserve par un autre rédacteur
dans un contexte séparé, sans lui communiquer les gabarits d'entraînement.
Il ne s'agit pas d'une validation indépendante par des humains. Douze groupes :
deux événements et deux causes échangeables ; un nom Python et deux opérations
(double vs carré). Figer les entrées avant entraînement. Produire pour la
lecture quatre conditions sur les mêmes contenus : question et document
familiers, question nouvelle seule, document nouveau seul, les deux nouveaux.
Pour Python, une consigne familière et une nouvelle ; le nom de fonction est
donné dans le texte. Les noms et les causes des groupes sont hors du nouveau
train. Vérifier la séparation et les limites sans prédire les réponses.

**Critères fixés.** Une paire vaut un point si le texte entier des deux
réponses est exact avec arrêt ; code comparé comme texte, jamais exécuté.
Seuil principal du candidat avec révision : ≥ 8/12 en double nouveauté de
lecture et ≥ 8/12 en Python à consigne nouvelle. Sur la réserve connue GI-01,
mesurer à la fois les totaux et la conservation **des mêmes** paires ou
absences réussies par le parent. Pour conclure « sans oubli » ici, conserver
toutes ces réussites ; de nouvelles réussites ne compensent pas une perte.
Vérifier aussi les 6 consignes ouvertes GI-02 déjà connues. Aucune adaptation
au moment de la mesure. Un refus, une sortie inachevée ou un fragment pertinent
n'est pas une réponse complète. Archiver les prédictions des quatre modèles.

Diagnostics supplémentaires, sans sélection des poids : rejouer les paires
GI-03 en prenant **GI-03** comme référence des acquis récemment appris ;
présenter six paires de règles de sélection définies dans la consigne au moment
de l'inférence. Dans chacune, même document et même signal, seule la convention
gauche/droite s'inverse. Ne pas confondre ces tâches nouvelles avec les
paraphrases de tâches déjà enseignées.
