# Corriger la confusion sans agrandir le modèle

`GENESIS_NN_BACKEND=c python -m tools.diagnostic_remedy --out runs/d20-remedy`
entraîne les quatre bras l'un après l'autre depuis les mêmes poids de Common-01.
Le bras lexical conserve en BPE les mots alphabétiques présents dans au moins
quatre documents d'apprentissage distincts et dans plus de la moitié de ces
documents. Sur les dix fiches, il ajoute **départ** et **arrivée**, pas les
noms de villes : ces derniers restent copiables. La règle ne consulte ni les
réponses ni la réserve. Le bras « exemples » ajoute des questions contrastées
sur douze nouveaux arrêts ; une fiche à une seule ligne peut aussi bien permettre
une réponse qu'exiger une abstention. Tous les bras revoient les mêmes 256
anciens exemples, à raison d'un sur quatre par mise à jour.

| Bras (840 mises à jour chacun) | Vus | Reformulés | Ville changée | Paire juste dans les deux ordres | Refus justifiés si ligne retirée |
|---|---:|---:|---:|---:|---:|
| Témoin avec rejeu | 10 | 0 | 10 | 0 | 0 |
| Encodage seul | 20 | 5 | 20 | 20 | 10 |
| Exemples seuls | 10 | 0 | 10 | 0 | 0 |
| Encodage + exemples | 20 | 0 | 20 | 20 | 20 |

Chaque colonne porte sur 20 cas de développement. Les documents réordonnés
et ceux dont on retire une ligne n'ajoutent pas de nouveaux domaines. La
correction élimine les deux collisions de cibles et résout ici la sélection
du bon champ. **Elle ne résout pas la reformulation.**

Sur les 120 anciens cas de développement, le parent en réussissait quatre ;
le bras combiné en conserve deux, en perd deux et en gagne douze. Le gain net
ne doit pas masquer les régressions. La mesure par cas et les empreintes des
quatre bras sont dans `remedy/comparison.json` ; seuls les poids du bras combiné,
désigné à l'avance, sont conservés. Aucun changement dans le chat.
