# P01 : un gain sur certaines formulations, mais dépendant de l'ordre des faits

Sur les trois familles de questions réservées, le candidat varié résout les
deux questions de **6/36 paires**, contre **3/36** pour le parent et le témoin
canonique. Les six réussites sont sur fiches complètes, soit **6/18** : le
minimum fixé avant apprentissage était **9/18**. Toutes surviennent quand
« Départ » est sur la première ligne. Sur les neuf combinaisons famille/trajet,
**aucune** n'est résolue dans les deux ordres. Les réponses exactes prises
isolément (33/54 questions solubles, contre 15/54 pour le parent) ne doivent
donc pas être interprétées comme une compréhension robuste du sens.

| Système | Paires inédites justes / 36 | Paires avec indices recombinés / 24 | Paires de prose / 12 |
|---|---:|---:|---:|
| Parent D20 | 3 | 0 | 0 |
| Même budget, questions canoniques | 3 | 0 | 0 |
| Même budget, questions variées | 6 | 0 | 0 |
| Recherche lexicale | 0 | 0 | 0 |
| Toujours s'abstenir | 0 | 0 | 0 |

Sur les 18 questions inédites sans le fait demandé, le candidat ne donne
aucune abstention correcte : neuf réponses non étayées et neuf sorties
inexploitables. Il n'obtient aucun refus justifié sur les six cas de prose
incomplets. Sur le diagnostic D20, il conserve les 20 paires correctes sur les
trajets connus réordonnés, gagne cinq reformulations sur vingt, mais passe de
20 à 10 refus corrects sur les anciennes suppressions. Dix des quatorze
anciennes réussites Common-01 sont perdues. **Pas de promotion ni de
modification du chat, de la CLI ou de l'API.**

Pour reproduire : `GENESIS_NN_BACKEND=c python -m tools.paraphrase_transfer --out runs/p01-test`.
Les [critères et partitions](protocole.md) et les [deux modèles](apprentissage.md)
précèdent l'ouverture du test. `transfer/report.json` contient les empreintes,
résultats par famille et mesures de rétention ; `transfer/predictions.json.gz`
conserve chaque sortie, indexée par famille, trajet et ordre. La réserve est
maintenant publique : elle n'est plus un test aveugle pour un prochain modèle.
