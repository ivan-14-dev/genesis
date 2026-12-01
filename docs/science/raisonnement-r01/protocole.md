# R-01 — raisonner au-delà de la copie

Registre interne du 29 novembre 2026, écrit avant exécution. Question : Genesis
change-t-il sa conclusion quand on ne change qu'une relation, et sait-il expliquer
une déduction plutôt que retrouver un mot ? Hypothèse à éprouver, pas à supposer :
les capacités du lecteur, du chat libre et du raisonneur à grammaire bornée diffèrent.
Ne pas les additionner en un « score d'intelligence ».

- **Données** : uniquement les histoires, prémisses et suites synthétiques du
  [corrigé fixé avant exécution](cas.json). Ni entraînement, ni recherche externe,
  ni modèle de chat activé. Une base SQLite en mémoire neuve à chaque question ;
  les observations des suites ne sont conservées que dans cette base jetable.
- **Lecture et histoires en français libre** : un témoin de lecture directe,
  quatre problèmes à deux variantes (deux ou trois liens, exception, élimination),
  deux cas sans réponse unique. Réponse possible en un mot présent dans le texte :
  soumettre les mêmes passages au lecteur LC-02 et au chat ordinaire. Le chat
  reçoit en plus deux problèmes à deux variantes dont la réponse doit être calculée
  (quantité et durée). Ne pas noter le lecteur sur un nombre qu'il ne peut émettre.
  Exactitude du mot ou du nombre, casse et ponctuation finale ignorées. Dans les
  cas insuffisants, noter séparément la clarification du lecteur et la réponse
  explicite « indéterminé » demandée au chat. Une clarification générique ne
  prouve pas l'identification du chaînon manquant. Relire les réponses brutes pour
  signaler une éventuelle bonne réponse en prose écartée par le format.
- **Déduction symbolique** : trois paires, classes fictives, arêtes inversées,
  contradiction et chemin alternatif. Soumettre d'abord les prémisses au mode
  `suppose :` ; exiger à la fois le bon statut **et** les références aux bonnes
  prémisses (numéro et texte), sans crédit à un refus générique. Rejouer après
  inversion de l'ordre des prémisses ; c'est un diagnostic dépendant. Soumettre
  les mêmes faits en prose sans la commande, avec demande d'un seul verdict, pour
  distinguer raisonnement et accès au raisonneur depuis une consigne libre.
- **Induction numérique** : quatre préfixes, deux familles. Donner les nombres
  observés, jamais les trois suivants. Comparer les trois prédictions aux valeurs
  du générateur fixé avant l'essai et à la prolongation du dernier écart. Cela
  teste l'extrapolation vers ce générateur, pas l'unicité d'une loi mathématique.
- **Unité de réussite** : les deux variantes correctes pour réussir une paire ;
  une prévision doit donner ses trois entiers exacts. Rendre aussi les dénominateurs
  par question. Répondre toujours par le même mot ne résout pas une paire aux
  réponses opposées. Pas de seuil de déploiement ; une seule passe, sans corriger
  les sujets, les modèles ou le barème après lecture des résultats.
- **Budget** : moteurs locaux appelés successivement, un thread numérique,
  plafond Linux de 512 Mio d'espace virtuel et 120 s. Empreinter le corrigé, les
  poids, le pilote d'essai et les sources Genesis utilisées : cette copie de
  travail contient des évolutions non commitées du chat.
