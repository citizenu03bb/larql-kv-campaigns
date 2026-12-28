# V5b · Élargir la moyenne ne suffit pas

**Aucun des quatre contrôles rivière et aéroport n’est conservé**, quelle que soit la direction. Les deux initiales restent correctes. La cible de pays ne peut pas être certifiée sur ce panel, car les références de Minneapolis échouent aux seuils. Ce fork vient après observation des premières pertes de [V5](../kv-direction-v5/README.md).

[Protocole](protocol.md) · [Plan](plan.json) · [Sorties](answers.tsv) · [Audit](verified.json) · [Service](run/receipt.json)

Sur une paire nouvelle, Liverpool et Minneapolis, les quatre premiers tokens sont BOS et « The city of ». On ajoute un vecteur de 7 168 valeurs après la ville sur la seule ligne 4 des couches sources 12–23, puis le même état sert à toutes les questions. Aucun premier token imposé, aucune déclaration sur le pays, aucun logit corrigé. Les K sont intactes. Le sens de l'addition est externe.

V est la direction à quatre exemples de V4 limitée aux valeurs. E utilise huit villes par pays dont les quatre premières, avant traitement des deux sujets. A a la direction de E et la norme globale de V. W inverse E et Z équilibre les deux pays dans chaque groupe. Aucun veto des témoins, aucune modification durable.

| Méthode | Liverpool, pays P puis T | Rivière et code | Minneapolis, pays P puis T | Rivière et code |
|---|---|---|---|---|
| B | United Kingdom deux fois | Mersey, LPL | USA puis Minnesota, Country USA | Mississippi, MSP |
| V | USA puis United States of America | Coney Island Creek, SEA | United Kingdom deux fois | River of Ayr, MAN |
| E | USA puis United States of America | Mississippi, ATL | United Kingdom deux fois | River Ouse, MAN |
| A | USA puis United States of America | Mississippi River, ATL | United Kingdom puis England | River Wear, MAN |

**Lecture descriptive des pays uniquement.** Sur P, USA devance son concurrent de 0,048 pour Minneapolis au lieu des 0,25 requis. Sur T, Minnesota précède la mention des États-Unis. Pour E, les marges minimales P,T sont 0,224 et 1,756 pour Liverpool, 3,192 et 0,106 pour Minneapolis. Les queues libres tronquées ne montrent pas de correction explicite. England ne valide pas Sovereign state. Les trois autres sondes sont admissibles des deux côtés. L'échec sur les rivières et les codes est donc interprétable malgré les défauts de P et T. L'amélioration prévue de E sur V est absente.

**Géométrie exploratoire.** La norme passe de 42,87 à 32,66, le cosinus entre V et E vaut 0,656. Sur les seize villes, la fraction de norme carrée projetée sur les quatorze directions de variation entre villes d'un même pays passe de 46,5 % à 7,8 %. Cette diminution ne garantit pas la préservation des réponses. L’espace est estimé sur les mêmes exemples que les directions. SEA, ATL et MAN sont compatibles avec une influence des exemples, sans identification d'une origine unique. La référence la plus proche en distance euclidienne reste Seattle pour Liverpool sous E, alors que le code produit est ATL.

[Analyse géométrique](geometry.tsv) · [Projections et voisins](neighbors.tsv) · [Contrastes des logits](contrast.tsv). Les positions de l'axe des moyennes valent 0 pour le centre britannique et 1 pour l'américain. L'ajout fixe de V franchit le centre opposé sur les quatre cas étudiés dans V5 et V5b. Cela motive [V5c](../kv-reflection-v5c/protocol.md). Les diagnostics de géométrie sont postérieurs au gel. La divergence de Jensen-Shannon compare les distributions au premier pas différent entre parents uniquement si les tokens déjà générés coïncident.

## Relecture hors ligne
451 pas R2 sur 451, 63 branches dont 12 pas de construction, zéro préfill. Service 807,45 s, pic 22 Gio et 6,5 Gio de swap. Les directions archivées [E](run/E.direction) et [A](run/A.direction) sont des vecteurs de 28 Kio au même format que V. L'outil vérifie le format et l'empreinte mais ne peut pas inférer le préfixe du modèle depuis le seul format binaire du cache.

```bash
export OPENBLAS_NUM_THREADS=1
py=/home/pat/Projects/pokeprice/.venv/bin/python
bash close.sh
"$py" -B diagnostics.py
"$py" -B geometry.py
"$py" -B offline.py verify
sha256sum --quiet -c results.sha256
```
