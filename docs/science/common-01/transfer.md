# Décision de transfert : ne pas promouvoir

`python -m tools.common_transfer --out runs/transfert.json`. Les trois jeux de
poids étaient déjà publiés avant l'ouverture de la réserve. Le candidat final
ne fournit **aucune des 19 réponses attendues**, contre trois pour la recherche
lexicale et aucune pour le chat par défaut. Sur quatre demandes sans réponse il
s'abstient correctement une fois, avance deux réponses non étayées et produit
une sortie inexploitable. Le chat par défaut s'abstient quatre fois sur quatre.

Le critère fixé dans `protocol.md` échoue. Les 31 136 paramètres représentent
un modèle commun effectivement entraîné, **pas** une avancée généraliste
démontrée. Garder les moteurs livrés ; conserver les poids pour la recherche,
sans les proposer comme moteur normal du chat. La réserve est désormais
publique : prévoir de nouvelles sources indépendantes pour un futur candidat.
