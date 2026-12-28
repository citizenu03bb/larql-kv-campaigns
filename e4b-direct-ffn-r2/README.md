# E4B · Moteur R2 avec FFN direct et attention préparée

**La médiane tombe à 1,320 s par token avec la tête de sortie.** Sur les 231 pas mesurés de la même façon dans les trois services, la médiane avec contrôles et sauvegarde des preuves passe de 11,699 à 1,391 s, soit **8,41 fois plus rapide**. Les 234 argmax, les 64 pas de suite inclus et les 20 verdicts de v2 sont conservés. Les caches de sortie et les logits R2 sont identiques à ceux de la [révision R1](../e4b-direct-ffn-r1/README.md) à l’octet près. Les deux révisions rapides diffèrent numériquement de v2.

## Où passe le temps

| Lecture | Historique v2 | R1, FFN direct | R2, FFN direct et attention préparée |
|---|---:|---:|---:|
| Médiane des traces comparables, 231 pas | 11,699 s | 2,116 s | 1,391 s |
| Médiane du moteur avec tête de sortie, 234 pas | non instrumenté | 2,044 s | 1,320 s |
| p95 du moteur avec tête de sortie | non instrumenté | 2,280 s | 1,420 s |
| Médiane de déquantification explicite par pas | non instrumenté | 0,720 s | 0 s |

Les traces mesurent du départ de la commande à la fin de la vérification du résultat. Elles incluent copie du cache, sérialisation et écritures synchronisées. Les trois commandes où R1 rejoue aussi l’ancien moteur ont été exclues des trois colonnes de la première ligne. R2 relit en outre ses références R1 à chaque pas. Les chronos du moteur incluent la projection vers les 262 144 scores et excluent l’archivage. La dernière ligne mesure la matérialisation des poids f32 dans le tampon de travail. Les noyaux quantifiés continuent bien de lire et décoder des blocs Q4_K et Q6_K.

Le premier changement réutilise le FFN quantifié du préfill et évite de matérialiser gate, up et down à chaque token. Les deux contrôles à chaud de R1 donnent 10,934 → 1,883 s et 12,278 → 2,114 s sur des clones des mêmes entrées. Le second changement déplace la matérialisation des quatre matrices d’attention de chaque couche à la création du décodeur. Il n’active pas le chemin global de matvec incompatible avec le partage KV. Les 18 couches consommatrices continuent de lire L22 ou L23. Chaque séquence possède son propre cache KV.

## Coût à froid et choix du moteur

R2 conserve 168 matrices d’attention fixes, **2 569 011 200 octets (2,39 Gio)** de f32 hors métadonnées et temporaires. Leur préparation a pris 1,410 s. Le premier décodage a pris 66,557 s à froid. Il reste dans les 234 mesures. Les 233 autres pas prennent 1,327 s en moyenne. La moyenne sur les 234 pas, préparation et premier décodage inclus, vaut 1,611 s hors chargement du modèle et preuves. Le service entier a duré 431,365 s, soit 1,843 s par pas en répartissant son démarrage et les imports sur ce lot. Les contrôles externes des empreintes ne sont pas inclus.

R1 a payé le premier accès à froid lors de son témoin historique, avant son premier appel direct. Cet ordre empêche une comparaison propre du démarrage entre variantes. Les services n’ont pas été randomisés. Conserver un décodeur R2 pour une série de requêtes sur le même index permet de réutiliser la préparation. R1 évite la réservation permanente de ces matrices si la mémoire est limitée. Les chiffres portent sur ce CPU et sur des contextes courts. Ils ne mesurent ni un prompt complet de bout en bout ni la vitesse garantie d’une autre machine.

## Équivalence et limites scientifiques

Les 26 parents et leurs logits proviennent directement de [KV-Continuation v2](../kv-continuation-v2/README.md). Les 170 pas principaux voient exactement les mêmes entrées. Sur ces pas, l’erreur L2 relative médiane des logits par rapport à v2 vaut 3,46 × 10⁻⁷ et l’écart absolu maximal 4,58 × 10⁻⁵. L’avance minimale d’un gagnant historique est 0,21087. Elle dépasse largement deux fois ce dernier écart. L’erreur d’un noyau isolé ne se transpose pas directement à celle du vecteur final. Les 64 pas libres utilisent les nouveaux caches et suivent leurs propres argmax. Tous conservent les mêmes ID et fins. Aucune tolérance n’a remplacé les seuils v2 pour recalculer les résultats.

La vérification compare les logits, les caches avant et après chaque intervention, les 128 hybrides, les 16 relectures internes, les témoins, tous les veto et les agrégats. Aucun vecteur de logits ni cache de sortie R2 n’est bit à bit identique à v2. Les verdicts négatifs de v2 subsistent. La comparaison porte sur les entrées archivées de v2 seulement. En particulier, [les conclusions v3](../kv-intersection-v3/README.md) restent celles du moteur historique. Les deux révisions ajoutent 471 appels d’ingénierie (237 + 234), sans nouveau préfill. Les compter séparément des 378 appels de recherche des trois campagnes.

## Utilisation

Le [correctif cumulatif R2](direct-ffn.patch) s’applique seul sur la base M2b locale 5f25c4984d7bb1cd5cf9464c39d77ae14ee5983d. Il inclut les deux entrées rapides. La compilation testée utilise la copie privée des sources de v1 avec son garde supplémentaire du préfill. Le correctif modifie trois fichiers de larql-compute. Aucune branche Git, aucun poids, index ou patch persistant n’a été modifié. Le répartiteur d’origine reste inchangé.

Exemple à l’intérieur d’une fonction Rust qui dispose déjà de weights, index et d’un cache issu du préfill, avec propagation des échecs par Option. Créer le décodeur une seule fois par modèle et index immuables.

```rust
use larql_compute::kquant_forward::PreparedQuantFfnDecode;

let decoder = PreparedQuantFfnDecode::new(weights, index, 2_569_011_200)?;
let (hidden, timings) = decoder.step(token_id, &mut cache, abs_position)?;
```

Utiliser le premier ID choisi par le préfill pour une génération native. Avancer la position absolue à chaque pas. Après une erreur, repartir d’un cache valide. Les chemins rapides refusent les configurations non prises en charge, les surcharges FFN et M2B_LAYER. Pour la variante sans préparation, appeler predict_kquant_decode_step_quant_ffn. Pour une reproduction à l’octet près de v2, conserver predict_kquant_decode_step dans l’environnement historique.

## Contrôles et reproduction

Le gel avant calcul porte l’empreinte SHA-256 `1c1240d9afe1d2b3ceb3155a137f71cb808e27b275b55435ec472743f799ae92`. Service unique CPU larql-ffnr2-run-a063ce5e07, retour 0, 234 appels et 234 positions, aucun pas omis. Pics observés de 22,00 Gio de mémoire et 3,44 Gio de swap. Les plafonds du service étaient 22/24/8 Gio. Le [protocole](protocol.md) précise la modification du contrôle de disponibilité avant départ pour R2. Les 17 fichiers du modèle ont été contrôlés avant et après.

Les [tests de larql-compute](cargo.log) avec heavy_tests et les [tests du programme](build.log) totalisent 1 063 réussites, 0 échec et 5 ignorés (2 tests de la bibliothèque et 3 exemples de documentation). Le test ajouté vérifie la limite d’allocation et l’identité binaire de deux déroulements indépendants. Le contrôle git apply --check a réussi sur la base indiquée. Pour reconstruire le programme, travailler sur une copie distincte avec cargo.sh et build.sh afin de préserver les bibliothèques liées et les empreintes.

[Plan](plan.json) · [Programme Rust](kv.rs) · [Décisions](decision.json) · [Comparaison](comparison.json) · [Mesures individuelles](metrics.tsv) · [Preuves](verified.json) · [Manifeste](results.sha256)

Depuis ce répertoire, vérification sans inférence avec le tokenizer local et les archives voisines.

```sh
sha256sum --quiet -c results.sha256 run.sha256 freeze.sha256
OPENBLAS_NUM_THREADS=1 /home/pat/Projects/pokeprice/.venv/bin/python -B compare.py
```
