# Utiliser Genesis partout

Genesis tourne avec Python 3 et sa bibliothèque standard, sur processeur, et sur cartes graphiques quand leurs
bibliothèques de calcul sont installées. Les mêmes commandes servent sur un petit appareil, un ordinateur ou un
serveur : Genesis regarde la machine au démarrage et s'y adapte.

## 1. Ce que Genesis utilise sur ta machine

```bash
python -m genesis hardware          # résumé lisible
python -m genesis hardware --json   # le même rapport, pour un programme
```

Le rapport donne les cœurs que Genesis peut utiliser, la mémoire, les instructions vectorielles choisies par ses
noyaux de calcul (scalaire, 2 voies, AVX, AVX-512) et la présence d'une carte graphique NVIDIA. Genesis en déduit un
profil :

| Profil | Machine | Ce que Genesis utilise |
|---|---|---|
| `device` | 2 cœurs ou moins, ou moins de 2 Go de mémoire (carte IoT) | 1 fil de calcul |
| `desktop` | un ordinateur courant | autant de fils que de cœurs, 8 au plus |
| `server` | 8 cœurs ou plus et 16 Go ou plus | 8 fils pour les noyaux, bancs de tests en parallèle |

`genesis start` applique ce profil au démarrage. `GENESIS_NN_THREADS` fixe toujours le nombre de fils à la main.
Les résultats sont identiques au bit près quel que soit le nombre de fils : seule la vitesse change.

Une carte graphique est utilisée quand les bibliothèques de calcul de son pilote se chargent (CUDA et cuBLAS pour
NVIDIA, ROCm et rocBLAS pour AMD) ; sinon le rapport dit ce qui manque.

## 1 bis. L'agent des ressources

Genesis a un agent qui parle au matériel par ses pilotes et le garde de toute saturation :

```bash
python -m genesis agent inventory        # le matériel lu, ce qui manque et pourquoi
python -m genesis agent status           # mémoire, processeur, disques, cartes graphiques, température, batterie
python -m genesis agent plan --mode auto # où Genesis calcule : cpu, gpu, cpu+gpu ou auto
python -m genesis agent settings         # les réglages que la machine offre et leurs limites
```

- **Où calculer.** En mode `auto`, l'agent mesure la vitesse du processeur et de chaque carte, et répartit les
  grands produits de matrices en proportion (`genesis/nn/devices.py`). Les petits restent sur le processeur. Une
  carte pleine ou en panne rend sa part au processeur, qui la refait. Sur le processeur et sur des cartes
  simulées, le résultat est identique au bit près ; sur une vraie carte, il est égal aux dernières décimales près,
  car la carte additionne dans un autre ordre.
- **Pendant l'apprentissage.** Toutes les 15 secondes, le gardien (`genesis/nn/guard.py`) lit la machine par
  l'agent. Machine chargée (moins de 15 % de mémoire libre, processeur surchargé, trop chaud, batterie faible) :
  lots deux fois plus petits et un fil de moins. Mémoire presque épuisée (moins de 5 %) : point de reprise, pause,
  puis les dernières couches ajoutées sont rendues. Un point de reprise est écrit tous les 500 pas : après un
  redémarrage, l'apprentissage reprend là où il en était.
- **Réglages du matériel.** Genesis trouve lui-même les réglages que la machine offre (mode et fréquence du
  processeur, mémoire d'échange, lecture anticipée des disques, puissance des cartes NVIDIA) et leurs limites, lues
  sur le matériel et ses pilotes, qu'il ne dépasse jamais. Il essaie un changement, mesure le travail avant et
  après, et ne le garde que s'il aide et que la machine reste stable. Si la machine devient instable après un
  changement, il remet lui-même les anciennes valeurs. Chaque changement est écrit dans un journal. C'est coupé
  par défaut : le propriétaire de la machine l'active avec `GENESIS_ALLOW_HARDWARE_CHANGES=1`, et il faut les
  droits d'administrateur.

## 2. Genesis comme service pour une application

`genesis start` sert l'interface de chat et une API JSON sur `http://127.0.0.1:8766`. L'identité vient de la
politique signée de Genesis : chaque application reçoit son propre jeton (`genesis admin token --name app
--role user`, voir le README), envoyé dans l'en-tête `Authorization: Bearer …`.

Conversations, qui apprennent et gardent la mémoire :

- `POST /api/conversations` avec `{"lang": "fr"}` crée une conversation ;
- `POST /api/conversations/<id>/messages` avec `{"text": "...", "lang": "fr"}` renvoie la réponse de Genesis.

Compétences sans état, qui n'écrivent rien en mémoire :

- `POST /api/v1/sequence` avec `{"terms": [1, 1, 2, 5, 14, 42, 132, 429], "k": 5}` renvoie les termes suivants et
  la règle trouvée, ou `"next": null` quand aucune règle n'explique tous les termes ;
- `POST /api/v1/grid` avec une tâche `{"train": [{"input", "output"}, ...], "test": [{"input"}, ...]}` renvoie
  jusqu'à trois réponses par grille de test, chacune avec son programme ;
- `GET /api/v1/hardware` renvoie le rapport de la section 1.

Pour servir d'autres machines du réseau : `genesis start --host 0.0.0.0 --allow-host genesis.lan`, et exige un
jeton dans la politique (`require_auth`).

## 3. Sur un petit appareil (IoT)

Deux façons de faire :

- **Genesis sur l'appareil**, s'il fait tourner Python 3 (Raspberry Pi, passerelle) : le profil `device` s'applique
  tout seul.
- **L'appareil envoie ses mesures à un Genesis du réseau** : [`examples/iot_sensor.py`](../examples/iot_sensor.py)
  lit un capteur, envoie les dernières mesures à `/api/v1/sequence` et reçoit les valeurs suivantes. Un
  `"next": null` veut dire « pas de prédiction fiable » : l'appareil ne doit pas le prendre pour une valeur.

## 4. Derrière un chatbot

[`examples/chatbot_bridge.py`](../examples/chatbot_bridge.py) est un petit relais web : la plateforme de messagerie
(widget de site, Telegram, WhatsApp Business, Slack…) lui envoie chaque message, il le passe à Genesis et renvoie la
réponse. Il garde une conversation Genesis par utilisateur, donc Genesis se souvient de ce que chaque personne lui a
appris. Le jeton Genesis reste sur ta machine. Mets la vérification propre à ta plateforme dans `authorised`.

## 5. L'assistant : une page de chat et une API

```
python -m genesis assistant --open
```

ouvre une page de chat sur `http://127.0.0.1:8770/`. Chaque message va à la partie de Genesis qui lui convient :

- une liste d'au moins 6 nombres va à l'analyste des suites, qui donne les termes suivants et sa règle ;
- une tâche ARC en JSON (`train` et `test`) va au solveur de grilles ;
- un problème de calcul écrit va à Qwen3 quand ses poids sont téléchargés (`python -m genesis qwen fetch`), puis
  Genesis refait ses calculs et compare avec son propre solveur ; sans Qwen3, le solveur de Genesis répond seul ;
- tout le reste va à Qwen3 ; sans lui, Genesis dit ce qu'il sait faire au lieu de deviner.

Chaque réponse dit quelle partie de Genesis l'a donnée, et les mots de Qwen3 arrivent au fil de l'écriture. Dans
genesis-core, sans aucun modèle externe, la page fonctionne avec Genesis seul.

Pour une application ou un chatbot : `POST /api/ask` avec `{"text": "..."}` renvoie des lignes de JSON,
`{"token": "..."}` pendant que Qwen3 écrit, puis `{"done": true, "answer": "...", "by": "...", "details": {...}}`.
`GET /api/info` dit ce que cette installation sait faire. Le serveur n'écoute que sur 127.0.0.1 par défaut,
vérifie le nom d'hôte, n'accepte que du JSON de la même origine et répond à un message à la fois.

## Limites

Genesis répond quand une règle explique tout ce qu'il a vu, et se tait sinon. Il raisonne sur des suites, des
grilles, des faits enseignés et des petites histoires ; son modèle de langage écrit du français plausible mais ne
comprend pas encore ce qu'il écrit. Les scores de chaque module sont dans [`EVALUATION.md`](EVALUATION.md).
