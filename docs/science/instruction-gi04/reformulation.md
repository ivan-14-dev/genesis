# GI-04R — essayer une reformulation locale sans retoucher les poids

Préparation prospective après ouverture de GI-04. Diagnostic : sur un nom
inédit, le rédacteur réussit 12/12 paires Python en formulation familière, mais
0/12 avec la consigne d'un autre rédacteur. Tenter un mécanisme distinct, pas un
troisième entraînement sur la réserve.

**Intervention.** À partir du seul fichier d'exemples variés du train, regrouper
les exemples où la réponse contient le nom fourni dans le document. Déduire
des réponses les formats et des consignes les mots discriminants ; proposer
une formulation déjà illustrée seulement si un seul format est soutenu.
Le même GPT GI-04 `revision` devra ensuite rédiger, jamais l'index. Le texte de
l'utilisateur et la reformulation resteront distincts et audités. Le mécanisme
est lexical et limité aux documents qui contiennent un identifiant ; il ne
résout pas le problème général de compréhension. Pas d'activation par défaut.

**Mesure avant sélection.** Même modèle avec/sans index, aucune mise à jour
des poids. Ancienne réserve GI-04 **connue**, plus une extension gelée de 12
nouvelles paires Python et 8 demandes hors tâche, écrites dans un autre
contexte sans connaître le train ni les sorties. Pour qualifier ce seul usage :
≥ 8/12 nouvelles paires entières correctes, au plus une reformulation hors tâche
sur huit, et aucune ancienne réussite GI-01/GI-03 **du candidat GI-04** perdue.
Distinguer les réussites GI-01 déjà perdues par GI-04. Compter aussi les
variantes isolées, les non-interventions et les demandes ambiguës ; un retour
au GPT d'origine n'est pas une réponse correcte en soi.

Même plafond de 512 Mio et un thread. L'index est construit en mémoire sur des
exemples explicitement autorisés ; pas de réseau, d'apprentissage continu ni
d'exécution des brouillons de code. Aucune retouche d'index guidée par la
réserve fraîche. Résultats négatifs publiés au même titre que positifs.
