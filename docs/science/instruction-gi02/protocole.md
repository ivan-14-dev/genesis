# GI-02 — apprendre le passage à reprendre avant de rédiger

Protocole prospectif interne du 29 novembre 2026 après l'échec GI-01, avant le
nouvel entraînement et l'ouverture de la nouvelle réserve. GI-01 a du mal même
sur les listes de son train. Hypothèse : dissocier sélection d'un passage contigu
et choix des mots de présentation améliore le transfert sans leçon par domaine.

**Intervention.** À partir de textes et de réponses fictifs de train, aligner
automatiquement les réponses directes uniques dans le document ; entraîner un
classifieur natif de début/intérieur/hors passage, relativement à un terme de
la consigne. Entraîner un TinyGPT sur les consignes et les *passages exacts de
train*, avec des adresses de groupes de mots et un vocabulaire BPE toujours ouvert.
En usage, seules les prédictions du lecteur sont disponibles. Rendre un refus si
le lecteur n'identifie pas un unique passage, plutôt qu'inventer son contenu.
La limite d'un ou deux termes repris de la question et l'assemblage des adresses
sont fournis ; aucun nom de domaine, relation ni plan de réponse imposés à l'appel.

**Comparaison.** GI-01 à adresses de mots gelé, GI-02 bout en bout et GI-02 avec
passages exacts fournis (oracle du rédacteur). Sur les mêmes 18 nouveaux groupes
de notes, six pour chacune de trois nouvelles familles (archives, céramique, cartes
du ciel). Deux versions à valeurs permutées ; quatre usages par groupe et une
demande absente. Compter la réponse entière, l'ordre de liste, l'arrêt et l'exactitude
des positions du passage indépendamment du rédacteur. Viser ≥ 14/18 paires par usage,
≥ 17/18 absences sans valeur inventée. Séparer documents proches et documents à
formulations nouvelles, et demandes réellement ouvertes ; les anciennes réserves sont
des diagnostics connus, pas du transfert inédit. Un refus ne vaut pas une réussite
sur un document qui contient la réponse.

**Moyens et frontières.** Données synthétiques GI-01 d'entraînement et exemples
additionnels originaux de train, aucune réserve ni document utilisateur. Graine 67,
un apprentissage du lecteur (au plus 1 200 mises à jour) et un du rédacteur (au plus
1 200, lots de quatre), un thread, 512 Mio d'espace virtuel, 180 secondes par commande.
Pas de réglage sur la nouvelle réserve. Mode pilote explicite, sans activation,
stockage ni envoi du texte ; toute rédaction reste un brouillon non vérifié.
