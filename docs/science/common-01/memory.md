# Budget mémoire et précision

Linux, un thread et au plus 512 Mio d'espace d'adressage par processus.
`python -m tools.common_precision --out runs/precision.json` lance l'encodage
et les deux inférences dans trois processus séparés. Quantification symétrique
int8 par tenseur ; le moteur existant déquantifie en FP64 au chargement.

| Mesure locale | Natif | Int8 sur disque |
|---|---:|---:|
| Fichier de poids | 249 676 octets | 31 300 octets |
| Paramètres en mémoire | 249 088 octets | 249 088 octets |
| Pic RSS en inférence | 39 356 Kio | 39 472 Kio |

Une sortie change sur 23, ni réussite gagnée ni réussite perdue. **Le gain est
sur le support, pas en RAM.** Le RSS varie avec le système. La quantification
ne rend pas le candidat éligible. Les trois époques de préentraînement et les
deux adaptations n'ont pas excédé 36 Mio de RSS dans cet essai ; leurs reçus
indiquent les valeurs exactes. Il ne faut pas extrapoler à un grand modèle.
