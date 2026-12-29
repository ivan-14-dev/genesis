# GC-02 — mémoire de travail, hypothèse et révision

Protocole interne du 29 novembre 2026 avant implémentation et mesure. GC-01 génère
une réponse mais oublie l'histoire entre deux questions. Hypothèse : une mémoire
locale, bornée et révisable permet de changer de point de vue sans transformer
une supposition en fait. Ce mécanisme de mémoire est programmé, pas appris par le GPT.

**Intervention.** Mode terminal explicite, aucun stockage. Garder au plus la scène
R-02 courante et la dernière question comprise. Une hypothèse remplace un fait
numéroté sur une copie ; une correction explicite seule peut modifier ce fait.
Le remplacement complet de contexte et l'oubli effacent la question précédente.
Chaque citation doit provenir d'une position exacte dans un tour utilisateur,
y compris lorsque la source est hypothétique. Une entrée invalide ne doit pas
modifier la mémoire ni déclencher une réponse sur une ancienne question.

**Données et barème.** Aucun apprentissage. Poids GC-01 gelés. Douze conversations
synthétiques distinctes des leçons, réparties entre colis et atelier. Dans chacune :
poser une question, remplacer un lien en imagination, vérifier le retour à l'original,
essayer une correction invalide, corriger pour de vrai, obtenir la nouvelle réponse,
puis oublier et refuser de répondre sans contexte. Comparer à l'interface GC-01
sans mémoire sur la question isolée et au raisonneur alimenté à nouveau avec les
faits explicites. Exiger les deux valeurs opposées, les bonnes citations et leur
origine, pas seulement la présence d'un mot. Seuil : 12/12 parcours complets,
aucune mutation de la version de travail après hypothèse ou refus. Tester en plus
un changement de sujet, l'isolation des sessions, l'ambiguïté et les bornes.

**Budget.** Un seul processus d'inférence, un thread et 512 Mio d'espace virtuel,
120 secondes par commande. Pas d'entraînement, d'activation dans le chat servi,
d'accès au réseau ou de persistance du dialogue.
