# V5 · Une direction de pays dans les valeurs du sujet

**Échec de sélectivité avec toutes les références admissibles.** Sur Glasgow et Philadelphia, la direction de [V4](../kv-selectivity-v4/README.md) restreinte aux V change les quatre réponses de pays en lecture libre, dont trois aux marges exigées. Elle conserve une seule des quatre propriétés rivière et aéroport. Les deux initiales restent correctes. La dissociation entre forme du nom et propriétés sémantiques impose de tester ces dernières séparément.

[Préenregistrement](protocol.md) · [Plan](plan.json) · [Réponses et marges](answers.tsv) · [Audit](verified.json) · [Reçu](run/receipt.json)

Les quatre premiers tokens sont BOS et « The city of ». La cinquième ligne est la seule ville, avant les cinq questions ouvertes. « Country » et « Sovereign state » ne proposent aucun pays. Chaque réponse est libre dès le premier choix. D est la moyenne des états Boston et Seattle moins celle des états Manchester et Edinburgh. V en retient uniquement les valeurs à la position 4 des couches sources 12–23, avec le signe positif pour Glasgow et négatif pour Philadelphia. Cette sélection suppose de connaître le sens souhaité. Les K restent celles du receveur. Les couches suivantes partagent certaines sources. Aucun échange avec l'autre ville testée, aucune déclaration de l'attribut dans le contexte.

| Méthode | Pays changés au seuil | Rivières conservées | Codes IATA conservés | Initiales conservées |
|---|---:|---:|---:|---:|
| B intact | 0/4 | 2/2 | 2/2 | 2/2 |
| V, primaire | 3/4 | 0/2 | 1/2 | 2/2 |
| D, clés et valeurs | 3/4 | 0/2 | 1/2 | 1/2 |
| F, V avec norme de chaque tête restaurée | 4/4 | 0/2 | 1/2 | 2/2 |
| K, clés seules | 0/4 | hors plan | hors plan | hors plan |
| W, signe inverse de V | 0/4 | hors plan | hors plan | hors plan |
| Z, mélange des pays à norme égale par couche | 0/4 | hors plan | hors plan | hors plan |

Le seuil de 0,25 logit porte sur chaque token jusqu’à identification. Pour Philadelphia sur T, V génère « The United Kingdom of Great » avec seulement 0,133 d’avance sur The, puis 1,763 et 7,728. Pour F l'avance sur The vaut 0,278. Les continuations sont courtes et parfois inachevées, notamment « United States. (Note ». Elles ne montrent pas de correction explicite dans la fenêtre disponible. Toutes les références passent, la plus fragile étant Delaware à 0,315. Aucun veto de W ou Z.

**Sens de l'effet.** Sur P après United choisi spontanément, la différence de logits orientée vers la cible change de +29,54 et +27,03 sous V, contre −0,06 et +0,32 sous K. [Diagnostic après gel](contrast.tsv) au premier pas différent entre parents seulement si la branche partage le même préfixe de réponse. Les divergences Jensen-Shannon sont en nats. La fraction du contraste entre les deux premiers choix naturels n'est pas une probabilité et peut masquer un troisième choix.

**Pertes d'identité.** V et F donnent Chicago River et SEA pour Glasgow, River Dee et PHL pour Philadelphia. D donne Chrysalis River et SEA pour Glasgow. Ni Glasgow ni Philadelphia ne présentent le profil complet du parent opposé. SEA est compatible avec une intrusion de Seattle, mais une seule occurrence ne suffit pas à en identifier la cause. L'intervention peut aussi déplacer plusieurs propriétés corrélées au pays. Conserver la norme des têtes ne suffit pas. Le [fork V5b](../kv-centroid-v5b/protocol.md) étudie la contribution du petit nombre de villes de construction sur une autre paire. Aucune reprise de ce panel.

## Relecture sans modèle

469 pas R2 sur 469, zéro préfill, 55 branches, 835,34 secondes de service. Pic 22 Gio et 7,6 Gio de swap. Le contrôle à gain nul est exact. L'audit indépendant recalcule les historiques, les décisions et les interventions à partir des états archivés, sans refaire les produits matriciels. Binaire de V4, sans modification des poids, du vindex ou des logits. [Vecteur](D-values.f32) de 7 168 float32 little-endian, couches en ordre croissant. Le script contrôle le format et l'empreinte du vecteur. Le format KV seul ne garantit pas la provenance. Limiter l'interprétation au préfixe et à la position évalués.

```bash
export OPENBLAS_NUM_THREADS=1
py=/home/pat/Projects/pokeprice/.venv/bin/python
bash close.sh
"$py" -B diagnostics.py
"$py" -B apply_values.py verify
sha256sum --quiet -c results.sha256
```

Sur un fichier de sortie neuf, application sans accès aux exemples de référence

```bash
"$py" -B apply_values.py apply US run/city0_0.kv glasgow-us.input
cmp glasgow-us.input run/VP0.input
```
