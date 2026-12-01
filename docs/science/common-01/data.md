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
