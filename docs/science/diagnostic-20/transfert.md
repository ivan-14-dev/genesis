# D20 : résolution locale, pas de promotion

Le candidat fixé dans [l'expérience de correction](correction.md) a été essayé
sur **24 autres demandes** : papeterie, météorologie, tournoi et éclairage,
jamais utilisés pour adapter ses poids. La [réserve et la règle de décision](protocole.md)
précèdent l'adaptation. Les sorties individuelles figurent dans `transfer.json`.

| Système | Réponses exactes / 19 | Abstentions justifiées / 5 | Sorties non étayées sur les 5 cas sans réponse |
|---|---:|---:|---:|
| Chat par défaut | 0 | 4 | 1 |
| Rédacteur livré | 0 | 0 | 2 |
| Témoin lexical | 3 | 3 | 2 |
| Modèle parent | 1 | 0 | 3 |
| Candidat corrigé | 1 | 0 | 5 |

Une sortie invalide n'est ni une réponse ni une abstention justifiée. Le parent
et le candidat réussissent **deux questions oui/non différentes** ; le total
identique ne prouve pas que le candidat conserve les acquis. Aucun gain par
famille face au meilleur témoin. Le candidat reste un artefact de recherche,
sans remplacement du modèle du chat ou de l'API.

Reproduction : `GENESIS_NN_BACKEND=c python -m tools.diagnostic_transfer --out runs/d20-transfert.json`.
Les empreintes de la réserve et des deux manifestes sont contrôlées avant
inférence. Un thread, plafond d'espace d'adressage de 512 Mio. Le pic RSS de
l'image Python (`VmHWM`) est de 42 404 Kio pour les cinq systèmes évalués en série.

Prochain essai utile : distinguer, à document constant, deux intentions
paraphrasées **sans mot de champ partagé**, puis vérifier l'abstention en prose
sur des sujets de développement autres que les trajets. La présente réserve est
désormais publique et ne devra pas servir de test aveugle pour cet essai.
