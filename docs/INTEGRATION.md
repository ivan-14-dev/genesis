# Utiliser Genesis partout

Genesis tourne avec Python 3 et sa bibliothèque standard, sur processeur. Les mêmes commandes servent sur un petit
appareil, un ordinateur ou un serveur : Genesis regarde la machine au démarrage et s'y adapte.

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

Une carte graphique est signalée mais pas utilisée : le moteur de Genesis n'a pas encore de version pour carte
graphique, et le rapport le dit.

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

## Limites

Genesis répond quand une règle explique tout ce qu'il a vu, et se tait sinon. Il raisonne sur des suites, des
grilles, des faits enseignés et des petites histoires ; son modèle de langage écrit du français plausible mais ne
comprend pas encore ce qu'il écrit. Les scores de chaque module sont dans [`EVALUATION.md`](EVALUATION.md).
