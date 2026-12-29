# R-01 — où Genesis raisonne et où il perd le fil

**Résultat du 29 novembre 2026.** Le raisonneur symbolique retrouve une chaîne
de quatre prémisses, écarte une piste contradictoire et distingue un fait nié
d'une conclusion inconnue. Le lecteur neuronal LC-02 reconnaît les deux codes
du témoin direct, mais ne résout **aucune des huit questions** qui demandent de
combiner les informations. Une réussite du premier moteur n'est pas une
compétence apprise par les poids du second.

| Épreuve et critère | Résultat observé |
|---|---:|
| Lecteur neuronal : lire le code explicitement associé au nom | 2/2 réponses |
| Lecteur neuronal : deux liens, trois liens, exception, élimination | 0/8 réponses ; 0/4 paires |
| Lecteur neuronal : demander une précision si le trajet manque ou n'est pas unique | 2/2, sans expliquer le chaînon manquant |
| Chat ordinaire, base neuve sans GPT actif : mêmes huit questions de composition | 0/8 |
| Chat ordinaire : quantité après plusieurs opérations, durée avec tâches parallèles ou séquentielles | 0/4 |
| Raisonneur via `suppose :` : verdict **et** références aux prémisses exactes | 6/6 ; encore 6/6 lorsque les prémisses sont inversées |
| Même logique en un seul message de prose, sans `suppose :` | 0/6 |
| Mêmes faits enseignés un par un, puis question seule, dans le chat | 6/6 verdicts avec les bons identifiants de preuve |
| Induction numérique : trois prochains termes tous corrects | 4/4 préfixes ; 0/4 en prolongeant le dernier écart |

**Un raisonnement réussi.** Neri est décrit à la fois comme un dalin et comme
n'étant pas un dalin. Genesis n'utilise pas cette piste. Il cite les prémisses
4, 5, 6 et 7 : Neri est un merin, les merins sont des dorans, les dorans sont
des tavons et les tavons sont des vesins. Il conclut que Neri est un vesin.
Remplacer Neri par Orio dans la quatrième prémisse suffit à lui faire répondre
que l'information manque. Dans un autre scénario, il distingue une preuve
contredite d'une négation explicite sans preuve contraire.

**Un échec instructif.** Lise reçoit le pli de Varo, et le pli de Varo contient
du jade. À la question « Quel matériau Lise trouvera-t-elle dans son pli ? »,
LC-02 répond **« reçoit »**. Après échange des destinataires, le bon résultat
devient *mica*, mais la réponse reste *reçoit*. Les deux bonnes réponses étaient
des mots copiables : cet échec n'est pas imputable au vocabulaire de sortie ou à
une troncature. Le lecteur a sélectionné le passage sur Lise sans rejoindre celui
qui donne le contenu du pli.

Suite : [R-02 — relier les deux phrases, inverser un maillon et vérifier les citations](RELATIONS-R02.md).

**Calcul et présentation.** Le chat ne donne ni 22 ni 34 pour les bacs de jetons,
ni 12 ni 17 minutes pour le travail en parallèle ou en série. Les réponses libres
du premier passage ont été relues : aucune bonne conclusion en prose n'était masquée
par le barème exact. Le [complément de dialogue](raisonnement-r01/protocole-dialogue.md)
retire la demande « en un mot » de **toutes** les histoires : les 16 réponses sont
classées `unknown-topic` et aucune ne résout le cas ou n'explique l'insuffisance.
Ce n'est pas seulement un problème de format de sortie. En revanche, séparer
l'enseignement des prémisses de la question suffit sur les six cas de logique
compatibles avec la grammaire du chat. Ces relectures sont des diagnostics
**sur les mêmes cas**, pas des points de test à additionner.

**Induction plutôt que déduction.** Sur `2, 5, 7, 12, 19, 31, 50, 81, 131, 212`,
l'agent annonce `343, 555, 898`. Sur `84, 91, 96, 99, 100, 99, 96, 91, 84, 75`,
il prévoit `64, 51, 36`. Les deux suites à somme sont marquées `validated` par
l'agent, les deux à écart variable seulement `candidate` malgré les bonnes prévisions.
Un préfixe fini n'impose pas une continuation unique : les réponses sont notées
contre les générateurs choisis, pas contre une loi universelle.

## Reproduction et traçabilité

1. [Protocole prospectif](raisonnement-r01/protocole.md) et
   [corrigé](raisonnement-r01/cas.json) fixés avant appel aux moteurs. SHA-256 du
   corrigé : `d94eb2a3de179315abb584f8c736cf4f515806bce10674819a3be17913f490ef`.
   Calculs et continuations vérifiés indépendamment ; aucun appel au lecteur ne
   dépasse sa fenêtre de 64 jetons.
2. Barème vérifié contre un écho de la question, une fausse citation et une paire
   réussie à moitié ([tests](../../tests/test_reasoning_challenge.py)).
   Exécution locale du [banc principal](../../tools/reasoning_challenge.py) :
   [toutes les réponses et leurs métadonnées](raisonnement-r01/rapport.json),
   SHA-256 `21f452d095423c8993f39aeb6fff250f240c7e6c0a78223f87fce4b5daa3a779`,
   pic RSS 57 656 Kio. Les JSON contiennent uniquement des interactions synthétiques.
3. Après observation des erreurs d'aiguillage, exécution du [complément](../../tools/reasoning_dialogue_probe.py) :
   [réponses libres et preuves par message](raisonnement-r01/dialogue.json),
   SHA-256 `24c3c868899e1c6695ffd31e3fd9d8b9beeb3ba97b5cfbdfddddfde1b432e113`.
   Aucun entraînement de poids, changement du chat ou déploiement.

Depuis la racine du dépôt sous Linux, choisir des fichiers de sortie **inexistants** :

```sh
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 120s prlimit --as=536870912 -- \
  python3 -m tools.reasoning_challenge --out r01-local.json
GENESIS_NN_BACKEND=c GENESIS_NN_THREADS=1 timeout 120s prlimit --as=536870912 -- \
  python3 -m tools.reasoning_dialogue_probe --out r01-dialogue-local.json
```

Le rapport principal liste les empreintes des modules effectivement chargés, du
noyau numérique, des poids et des entrées. Le chat mesuré est **celui de la copie
de travail**, qui contient aussi des sources locales non commitées : la révision Git
seule ne garantit pas les mêmes résultats sur un clone. Les questions sont peu
nombreuses, les variantes appariées, et les opérateurs logiques et arithmétiques sont
fournis par l'architecture. Ce n'est pas un classement face à d'autres IA.
