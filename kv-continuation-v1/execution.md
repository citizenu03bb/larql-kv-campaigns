# KV-Continuation v1 · Exécution prospective

Révision retenue le 23 décembre 2026 après autorisation de poursuivre de bout en bout. Les quatre pièces de la révision 0.1 sont reprises intactes dans ce répertoire. `draft-0.1.sha256`, `design.sha256` et `freeze.sha256` identifient le plan, son rattachement au modèle et l'instrument avant la phase D. Aucun seuil ni exemple révisé. Aucun essai d'inférence préalable. Les tests de contrôleur utilisent exclusivement des données fabriquées.

## Instrument

Le répertoire privé `src/` vient de `git archive` du commit indiqué dans `revision`. Le nouveau fichier `kv.rs` est une cible exemple dans `crates/larql-lql/examples/kv_continuation.rs`. Le seul changement au moteur est consigné dans `prefill-guard.diff`. Trois sorties silencieuses en cas d'échec de l'attention sont remplacées par une erreur fatale. Le succès suit le chemin de calcul existant. Les checksums de tous les fichiers sources et le binaire sont consignés. Aucun changement de worktree, d'overlay ou de poids. Compilation CPU hors ligne, Cargo.lock figé, profil release et six tâches de compilation.

Le vérificateur de tokenisation Python lit les chaînes des TSV. Le mode check du binaire Rust vérifie séparément les mêmes découpages avec encode_prompt et la configuration native, sans charger les poids. Le préremplissage consomme 92 positions en D (69 à la ligne 01, 23 à la ligne 03) et 63 en Q (48 puis 15). Au plus 140 et 111 positions tous appels compris, soit 251 positions et 112 appels. Toutes les positions comprennent le BOS initial lorsqu'il s'agit d'un préfill. Les réponses et le sujet incluent l'espace précédant leur premier token.

Chaque phase admise a un service CPU unique. Il héberge le contrôleur Python et un seul worker modèle Rust par canal local. Les autorisations de calcul sont enregistrées avant l'envoi de chaque commande. Chaque issue est vérifiée à partir de la trace et des données brutes par un programme indépendant de la sélection des commandes. Le verrou partagé englobe le service et les contrôles d'intégrité. Le CPU utilise 10 threads Rayon et 1 thread OpenBLAS, sans parallélisme du tokenizer. Aucun service supplémentaire en cas d'échec.

## Traces et contrôle sans modèle

Les lignes de `trace.jsonl` forment des paires start/done. Les noms commencent par le numéro de ligne du budget et contiennent la forme puis le bras. Pour les deux copies complètes, le nom désigne le parent reconstruit. Chaque fichier `.f32` contient 262144 valeurs little-endian. Les fichiers `.kv` contiennent les 24 sources, chaque fois K puis V. Chaque matrice commence par deux u32 little-endian (indice de couche, largeur) puis les valeurs f32 en ordre de lignes. La longueur se déduit des ID et de la branche. Les fichiers `.before.kv` précèdent immédiatement le pas de décodage. Le fichier `verified.json` contient notamment le nombre et la norme des différences par couche si la porte factorielle a été atteinte.

On peut relire une phase close sans inférence depuis ce répertoire avec le Python de l'environnement pokeprice et NumPy. Le vérificateur ne lance pas le service.

```sh
sha256sum --quiet -c draft-0.1.sha256 design.sha256 freeze.sha256 D.sha256
/home/pat/Projects/pokeprice/.venv/bin/python -B seal.py D
```

En présence du manifeste de phase, seal.py vérifie aussi la correspondance avec le rapport archivé, sans le réécrire. Ne jamais relancer launch.py. Les entrées non ouvertes restent réservées si la découverte s'arrête.
