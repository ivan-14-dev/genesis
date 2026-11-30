# Modèle commun : protocole fixé avant apprentissage

Les 23 demandes originales sont des microtâches en français, pas un examen
généraliste. Quatre domaines, cinq familles, quatre cas sans réponse. Une
réponse exacte ignore casse, espaces horizontaux et point final, mais doit
respecter le contenu et les retours à la ligne. Les titres sont **contraints** ;
ce protocole ne mesure pas la qualité de la rédaction libre. L'absence de preuve
est mesurée sur les cas volontairement incomplets, pas par un juge de vérité
sur n'importe quelle phrase. Les sorties brutes sont conservées.

Témoins : chat Genesis dans une mémoire neuve par cas (vrais tours de dialogue),
rédacteur GI-04R avec les tours utilisateur comme document, et ligne présentant
le plus de mots communs avec la question (dernière ligne en cas d'égalité).
L'abstention canonique est « Non précisé. ». Le candidat reçoit les mêmes
consignes et documents que le rédacteur, jamais le domaine, la famille ou la réponse.

Critère préétabli pour **envisager**, sans automatiser, une promotion : dépasser
le meilleur témoin dans au moins deux familles sur les réponses justes ou refus
justifiés, sans perdre dans une autre famille, sans davantage d'affirmations sur
les cas incomplets que le meilleur témoin sur ce critère et sans perte d'un cas
réussi par le rédacteur précédent. Aucun choix d'hyperparamètre à partir de la
réserve. Une fois ouverte elle ne sera plus un test aveugle pour un futur essai.

Linux : `python -m tools.common_benchmark --out /tmp/point-zero.json`
(un thread, espace d'adressage plafonné à 512 Mio). Le RSS est le maximum du
processus complet, pas la somme de mesures par moteur.
