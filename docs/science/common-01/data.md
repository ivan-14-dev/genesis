# Données de l'essai

Huit notices et leurs déclinaisons ont été rédigées pour cette expérience.
Elles sont utilisables pour entraîner et évaluer Genesis. Aucune collecte de
conversations, de documents utilisateurs ou de textes externes. Le corpus
est petit, francophone et en grande partie construit sur des patrons : ce
n'est pas un échantillon représentatif du langage naturel.

Six ateliers servent à l'apprentissage ; les deux autres, avec des questions
reformulées, uniquement au développement. Les quatre sujets de `reserve.jsonl`
restent à part. `python -m tools.common_data --out runs/common-data` produit,
ligne par ligne, les textes et exemples autorisés et affiche leurs empreintes.
Des questions différentes portent sur une même note : sa présence seule ne
suffit pas à déterminer la sortie. Le volet `evidence` est séparé afin de
pouvoir mesurer l'effet de cette seconde adaptation.

## Préentraînement

`python -m tools.common_pretrain --out runs/common-pre` entraîne le Transformer
natif GI-01 depuis une initialisation aléatoire sur la prédiction du prochain
token (pas sur les réponses). Seuls les textes d'entraînement alimentent le
vocabulaire et les gradients. La perte en développement est pondérée par token.
Le mélange conserve au plus 64 notices, les gradients sont accumulés quatre
textes à la fois. Chaque époque publie un répertoire complet, jamais écrasé.
Pour reprendre après l'époque 1 : `python -m tools.common_pretrain --parent
runs/common-pre/epoch-1 --epochs 2 --out runs/common-reprise`. AdamW est
réinitialisé à chaque frontière d'époque, y compris sans interruption.

## Consignes

`python -m tools.common_adapt --data runs/common-data --out runs/common-consignes`
part des poids `pretrained/` et vérifie l'empreinte du fichier avant de lancer
840 mises à jour GI-03. Les réponses seules contribuent à la perte supervisée.
`dev.json` compare les poids avant/après sur quatre exemples par formulation et
par atelier de développement, y compris le changement de consigne sur une même
fiche, la correction de rendez-vous et la demande de précision. Ce contrôle
diagnostique n'est pas le test final.

## Fiabilité

Même commande avec `--stage evidence` et un autre répertoire. Cette phase part
des poids supervisés, alterne sept causes citées littéralement et entraîne sur
les calculs, les implications, les négations et les absences de preuve. Dans
chaque lot, une consigne antérieure sur quatre est rejouée. Les empreintes des
deux fichiers effectivement consommés figurent dans `adaptation.json`.
Les quatre paires de développement changent le document en gardant la question
fixe ; une paire ne compte que si les **deux** sorties sont exactes.
