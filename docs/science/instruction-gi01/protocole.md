# GI-01 — suivre une consigne sur un texte sans schéma de domaine

Registre prospectif interne du 29 novembre 2026, avant entraînement ou mesure.
Le mode GC-01 reçoit déjà le verdict et les emplacements à verbaliser. Ici le réseau
ne reçoit que deux textes : la consigne de l'utilisateur et un document facultatif.
Pas de graphe, leçon de relations, sélectionneur de tâche ou catalogue de phrases à la sortie.

**Hypothèse.** Un petit GPT autorégressif maison peut apprendre à choisir l'information,
à changer de présentation selon la consigne et à restituer des mots jamais rencontrés.
Comparer à initialisation et exposition identiques (1) BPE ouvert seul et (2) le même
GPT avec, en plus, des identifiants locaux pour les mots rares du document. La
liaison identifiant–orthographe est programmée ; le choix de l'identifiant et de
chaque jeton de sortie est appris. Tester aussi le second avant entraînement.

**Données autorisées.** Documents fictifs originaux, plusieurs familles de textes,
consignes et réponses. Aucun fichier personnel, téléchargement ou échantillon de
test dans le tokenizer, les poids ou le vocabulaire fréquent. La réserve comporte
24 groupes avec deux entrées : 8 sur la musique, 8 sur les jardins et 8 sur les
tissus, hors sujets d'entraînement. Sur chaque document : valeur d'une entrée,
titre court, liste dans un ordre imposé, et reformulation en phrase. Permuter les
deux valeurs en gardant les noms et la consigne ; réussir les deux versions est
nécessaire pour marquer une paire. Demander aussi une entrée absente. Les groupes
partagent des consignes : ce n'est pas une mesure de 24 domaines indépendants.
Garder séparément des demandes originales en prose, de calcul, de rédaction
et de programmation, sans présumer que le modèle saura y répondre.

**Mesures.** Sortie complète exacte, avec arrêt appris ; pour la liste, respecter
les deux valeurs et l'ordre demandé. Compter les refus appris sur les 24 absences et
les sorties inachevées ou invalides. Rapporter tous les témoins et les sorties libres.
Seuil exploratoire : ≥ 18/24 paires **par consigne** et ≥ 22/24 absences pour qualifier
le transfert contrôlé ; ne pas assimiler ce seuil à une compréhension ouverte.

**Budget.** Deux entraînements séquentiels, graine 59, même TinyGPT de dimension 32,
une couche, deux têtes, fenêtre 128, mêmes 1 536 lots de quatre. Un thread, 512 Mio
d'espace virtuel et 180 secondes par commande. Figer les deux poids et les cas avant
l'évaluation, pas de réglage sur la réserve. Génération locale optionnelle,
étiquetée non vérifiée ; aucune activation dans le chat, ni écriture de connaissances.
