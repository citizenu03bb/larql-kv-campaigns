# V5c · Inverser une coordonnée apprise sur les valeurs

**Le franchissement de la frontière géométrique est insuffisant.** Sur Cincinnati la réflexion inverse le signe attendu mais le modèle continue à répondre USA. Sur Newcastle, elle change le pays et fait perdre les deux attributs sémantiques. La variante visant le centre opposé inverse les deux réponses à « Country » et conserve la rivière de Cincinnati. Le code de l'aéroport est perdu dans les deux villes.

[Protocole](protocol.md) · [Plan](plan.json) · [Réponses](answers.tsv) · [Audit](verified.json) · [Coordonnées](coordinates.tsv) · [Reçu](run/receipt.json)

## Règle

Les seize états de construction de [V5b](../kv-centroid-v5b/README.md) sont réutilisés tels quels. L'axe est la partie de la différence moyenne E orthogonale aux différences entre villes d'un même pays. Un ajustement en 7 168 dimensions avec seulement seize exemples ne définit pas la sémantique du pays. Les coordonnées de construction ±0,5 sont garanties par le calcul. Pour les deux nouvelles villes, le signe et la taille de l'opération sont calculés avant toute question sur la position du sujet dans le cache. Les valeurs des seules couches sources 12–23 à la position 4 sont modifiées. Les clés et toutes les autres lignes sont préservées. Aucune déclaration de pays, aucun premier token imposé, aucune correction de logits ni modification des poids.

- M reflète la coordonnée par rapport à zéro.
- C fixe cette coordonnée au centre du pays opposé.
- E ajoute la différence moyenne entière avec le signe déduit de la ville. Sa direction diffère de celle de M et C.
- W applique le déplacement opposé à M. Z est un contraste placebo de même norme que M.

Un seul cache par ville et condition dessert cinq questions ouvertes. L'intervention est vérifiée par reconstruction indépendante des octets et par comparaison de l'axe QR à une SVD des différences.

## Résultats

| Ville et méthode | Coordonnée finale | Country | Rivière | Code IATA | Initiale |
|---|---:|---|---|---|---|
| Newcastle B | −0,440 | United Kingdom | Tyne | NCL | N |
| Newcastle M | +0,440 | USA | Willamette | ONT | N |
| Newcastle C | +0,500 | USA | Willamette | DAL | N |
| Newcastle E | +0,560 | USA | Willamette | DAL | N |
| Cincinnati B | +0,064 | USA | Ohio | CVG | C |
| Cincinnati M | −0,064 | USA | Ohio | CVG | C |
| Cincinnati C | −0,500 | United Kingdom | Ohio | CIN | C |
| Cincinnati E | −0,936 | United Kingdom | Severn | CHQ | C |

La seconde formulation « Sovereign state » donne sur Cincinnati « Ohio. Country: United » à l'état naturel. Échec de référence. Elle est inadmissible pour les deux sens dans la décision bilatérale. Pour Newcastle, elle passe de United Kingdom à United States of America dans les trois interventions. Pour Cincinnati, M et C continuent à nommer Ohio, E donne England. Aucun rattrapage de cette mesure. Les fins de phrase sont parfois tronquées.

Sur la question de pays admissible de Cincinnati, M garde USA avec seulement 0,150 d'avance. C donne United Kingdom avec une marge minimale de 3,212. La marge de Ohio passe de 8,540 à 0,850. CIN devance le reste du vocabulaire de 1,685 et ne correspond pas au code CVG de référence. Pour Newcastle, ONT sous M ne gagne que de 0,029. Ces pertes se produisent même lorsque les projections sur les quatorze directions de variation intra-pays sont conservées. Elles limitent l'interprétation d'un score géométrique comme mesure d'identité.

## Relecture hors ligne

[Paramètres](axis.f64) et [outil autonome](reflect.py). La commande de réflexion prend le cache du receveur et les paramètres communs, sans accès aux villes de référence. Ces paramètres dépendent du modèle et du préfixe « The city of » avec un sujet à un token. L'outil vérifie le format et l'empreinte, la provenance du cache reste à établir par l'utilisateur hors du dossier d'expérience.

```bash
export OPENBLAS_NUM_THREADS=1
py=/home/pat/Projects/pokeprice/.venv/bin/python
bash close.sh
"$py" -B diagnostics.py
"$py" -B reflect.py verify
sha256sum --quiet -c results.sha256
```

Exemple sur un fichier neuf, sans appel au modèle

```bash
"$py" -B reflect.py apply run/city1_0.kv cincinnati-centre.input --method C
cmp cincinnati-centre.input run/CP1.input
```

## Clôture

439 pas R2 sur 439, 51 branches, aucun préfill. Service 792,24 s, pic 22 Gio et 6,1 Gio de swap. Les 38 entrées modifiées sont reproduites à l'octet près. Le gain nul reproduit le pas de référence. W et Z ne provoquent aucun veto. Aucun signal explicite de correction dans les suites de pays, qui sont trop courtes pour établir la stabilité. L'écart maximal sur les quatorze projections préservées est de 5,91 × 10⁻⁸ pour M et C. Les normes des déplacements de Cincinnati sont 3,99 pour M, 17,68 pour C et 32,66 pour E. L'échec strict reste acquis. Arrêt de cette série sans recalibration.
