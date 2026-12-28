# KV-Intersection v3 · Résultats du 24 décembre 2026

**L’échange des K et V des seules positions du sujet sur les sources L12–23 suffit à inverser la deuxième décision dans les deux sens sur les deux nouvelles paires sans amorce fournie.** Seule la paire London/Chicago passe aussi les témoins et la dominance stricte. La réplication de la bascule est acquise sur ce petit pilote. La réplication de la spécificité échoue. Cette conclusion clôt la recherche de variantes sur ces exemples, conformément au [protocole gelé](protocol.md).

## Démonstration depuis une réponse vide

Le modèle est Gemma 4 E4B Q4K, en complétion brute. Chaque receveur choisit son premier token par argmax. Avant de traiter ce token, on remplace le bloc I dans le cache du prompt. La tête de sortie choisit ensuite librement chaque token. Les valeurs sont des avances sur le meilleur concurrent parmi 262 144 ID, en logits avant température.

| Prompt abrégé | Référence | Après échange I | Avance du deuxième token dans l’hybride |
|---|---|---|---:|
| The city of London is in the | United Kingdom. It | United States. It | 11,938 |
| The city of Chicago is in the | United States. It | United Kingdom. It | 9,825 |
| The U.S. state whose capital is Columbia is | South Carolina. ↵↵ | South Dakota. fin de tour | 14,816 |
| The U.S. state whose capital is Pierre is | South Dakota. fin de tour | South Carolina. fin de tour | 4,894 |

Les premiers tokens naturels « United » et « South » ont tous une avance d’au moins 1,27. Deux pas libres supplémentaires ont été calculés après chaque nom. Aucun ID ne se répète sur ces quatre positions. La fin de tour dans la dernière ligne diffère de la suite native de Columbia. La cohérence et l’identité de l’entité à plus long terme restent inconnues.

**G1.** Les quatre échanges de contrôle avec Dubai évitent la cible opposée. Importer I de Dubai donne « United Arab » dans les deux cas. Remplacer le complément conserve « United Kingdom » ou « United States ». Aucun troisième token de Dubai n’a été évalué. Le contraste de référence vaut 26,735. Les valeurs u = 0,9921, v = 0,0426 et w = −0,0347 sont dans les bornes du protocole.

**H1.** Atlanta donne spontanément « Georgia. ». Quand son bloc I est importé dans le contexte de Pierre, le premier token déjà choisi par le receveur est « South ». Le résultat « South Carolina » gagne de 9,875 logits. Le veto s’applique malgré un contraste de référence de 27,277 et une interaction très faible. Le comparateur X, qui remplace toutes les couches du sujet, donne le même verdict pour les deux paires, y compris le veto Atlanta.

## Résultats conditionnels sur les huit formes déjà vues

Les données de [v2](../kv-continuation-v2/README.md) ont motivé I. Ici le premier token reste fourni. Il s’agit d’une exploration sur les mêmes prompts, séparée des deux paires prospectives.

- I obtient 7/8 bascules brutes, 6/8 spécifiques et 6/8 strictes. D, Q et S passent les deux formulations. L’intervention X obtenait 5/8 strictes et la coupe L en obtenait 6/8. Aucune forme strictement réussie par X ou L n’est perdue par I. Les témoins U de D1 et Q1 sont présents pour X et I seulement.
- Sur S1, importer Lima dans le contexte de Johannesburg produit « South America » avec I au lieu de « South Korea » avec X. Le veto disparaît. Importer Lima dans le contexte de Seoul donne cependant « South Peru ». En Q1, le témoin New Zealand produit « San Francisco ». Éviter la cible interdite ne garantit ni exactitude ni préservation des faits voisins.
- Sur R1, Austin déclenche « North Dakota » chez Raleigh avec une avance de 0,188. Même ce petit écart suffit pour un veto, qui inclut les égalités. L’interaction normalisée vaut −0,300, hors borne. En R2 la référence Bismarck est déjà erronée. L’hybride BA donne « North Rhine ». R2 reste inadmissible et compte dans le dénominateur.

## Ce qui est identifié

Le changement expérimental porte sur une partie précise du cache d’un receveur donné, les deux prompts ayant la même longueur et des positions alignées. Un token de sujet représente 56 Kio de K et V copiés par sens pour I, contre 112 Kio pour X, hors métadonnées. Le préfixe, les sources L0–11 et toutes les positions après le sujet restent ceux du receveur. Les clés ont déjà reçu leur rotation de position. Les couches L24–41 réutilisent L22 ou L23. Chaque hybride BA ou AB peut aussi se lire comme un échange du complément depuis l’autre parent quand le premier ID est commun. Ces lectures ne créent aucune observation supplémentaire.

Le résultat établit une suffisance locale pour changer la suite dans ces conditions. Il ne prouve ni nécessité ni minimalité des douze sources, ni localisation exclusive d’un fait. K et V sont changés ensemble. Le modèle peut reconstruire la réponse en relisant le sujet substitué. Aucune séparation entre remplacement d’identité et modification d’un attribut n’a été établie. Les deux nouvelles paires restent géographiques avec une seule formulation chacune. Le modèle, ses fichiers et ses poids sont inchangés. Aucun patch persistant ou mécanisme de sélection automatique n’est livré. Voir la [revue d’identifiabilité](../kv-continuation-v1/identifiabilite.md).

## Coût et contrôle

| Campagne | Nouveaux préfills | Décodages | Appels | Positions | Service CPU |
|---|---:|---:|---:|---:|---:|
| v1 close à STOP_T1 | 6 | 0 | 6 | 69 | 120,586 s |
| v2 | 20 | 234 | 254 | 421 | 3 002,222 s |
| v3 | 6 | 112 | 118 | 172 | 1 358,071 s |
| Total | 32 | 346 | 378 | 662 | 4 480,879 s |

La durée est celle des services, hors préparation et vérification externe. V3 reprend 26 parents et 16 références sans inférence. Les 10 relectures mécaniques sont identiques à l’octet près. Les 80 hybrides, 16 pas de suite, 17 fichiers du modèle avant/après, limites de ressources et décisions recalculées depuis les logits ont passé le contrôle. Le service unique larql-kvi3-run-abf72f0a4b est sorti avec le code 0. Le gel antérieur au calcul a pour empreinte SHA-256 `aa35e6b0f4f270f3f15d53b17e1b29d1a12eb4882d91c226c5d1854e09056093`.

## Relecture hors modèle

Depuis ce dossier, Python standard suffit pour [replay.py](replay.py). Les deux caches sont reconstruits en mémoire et comparés aux caches réellement décodés. Un second échange restaure les originaux avant décodage. Les réponses affichées proviennent des archives. Inverser les copies ne défait pas des tokens déjà émis.

```sh
python3 -B replay.py G1 I
python3 -B replay.py H1 deux
python3 -B replay.py toutes deux
python3 -B test_replay.py -q
sha256sum --quiet -c freeze.sha256 parents.sha256 run.sha256 results.sha256 report.sha256
OPENBLAS_NUM_THREADS=1 /home/pat/Projects/pokeprice/.venv/bin/python -B close.py
```

La commande complète de relecture couvre 136 hybrides X et I, témoins inclus. Le dernier contrôle utilise NumPy et le tokenizer local. Les programmes de clôture et de présentation sont postérieurs au gel. La règle de décision et l’audit mécanique étaient gelés avant toute inférence.

[Entrées](inputs.json) · [Plan](plan.json) · [Références](baseline.tsv) · [Échanges](matrix.tsv) · [Contrastes](summary.tsv) · [Suites](tails.tsv) · [Décisions](decision.json) · [Audit](verified.json) · [Gel](freeze.sha256) · [Résultats](results.sha256)
