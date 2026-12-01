# GI-03 — l'utilisateur fournit les exemples, pas le domaine dans le code

Protocole prospectif interne après GI-02. Hypothèse : le même rédacteur à sortie
ouverte peut apprendre deux consignes choisies par le fournisseur de données,
sans reconnaître de domaine dans le logiciel. Contrairement à GI-02 il doit
pouvoir répondre à partir de la seule consigne, ou d'un texte ordinaire.

**Intervention et témoin.** Adapter une copie du TinyGPT GI-01 local gelé à des
triplets JSONL `instruction`, `document`, `answer`. Le témoin est le parent
inchangé. Tokenizer et architecture identiques ; seuls les poids changent.
Une adaptation sur données synthétiques originales produites pour l'étude,
aucune donnée privée, pas d'accès réseau, ni d'activation dans le chat. Le code
Python produit sera comparé comme texte, jamais exécuté.

**Épreuves.** Apprendre simultanément (1) à restituer la cause d'une décision
parmi deux explications possibles dans une note, (2) à écrire une petite
fonction Python dont le nom et l'opération sont imposés. Dans les deux cas, on
change une seule relation ou demande et les deux réponses doivent changer.
Réserver avant entraînement 12 groupes nouveaux par usage (noms, contextes et
causes absents du train) ; six réutilisent des formulations, six les changent.
Comparer les chaînes entières avec arrêt, pas la simple présence d'un mot. Viser
≥ 8/12 paires dans chaque usage, dont ≥ 3/6 formulations nouvelles. En outre,
rejouer la réserve GI-01 déjà connue (non réutilisée pour apprendre) et les six
consignes ouvertes de GI-02 pour observer oubli et transfert hors des deux
usages. Une régression sur les anciennes listes, valeurs, titres, phrases ou
absences doit être signalée même si le nouveau modèle atteint les cibles.

**Budget.** Un seul apprentissage, 1 152 mises à jour de quatre exemples,
graine 79 ; un thread numérique, 512 Mio d'espace virtuel, 180 s par commande.
Maintenir la lecture du fichier et le nombre d'exemples en mémoire bornés.
Ne pas réentraîner après mesure. Archiver les données inventées, les poids, les
prédictions complètes et leurs empreintes ; les conclusions portent sur ces
paires, pas sur Python en général, le raisonnement causal ou les assistants commerciaux.
