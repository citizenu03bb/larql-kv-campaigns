# V4b · Changer un symbole en conservant le numéro atomique

**Dissociation locale observée quand la relation est déclarée dans le contexte.** Sur deux éléments et deux formulations, remplacer les seules valeurs d’un token de symbole sur L12–23 change les quatre réponses de symbole et laisse les deux numéros atomiques et les deux réponses sur le cuivre corrects. Le contrôle de masse est inadmissible selon la règle gelée. Le succès strict complet n'est donc pas établi. Le remplacement du sujet sans déclaration entraîne aussi son numéro atomique.

## Protocole et résultats

[Protocole](protocol.md) · [Plan](plan.json) · [Gel](freeze.sha256) · [Réponses libres et marges](answers.tsv) · [Audit](verified.json)

Le test utilise Gemma 4 E4B Q4K avec le moteur [R2](../e4b-direct-ffn-r2/README.md). À partir du seul BOS archivé, les tokens des questions sont lus normalement. Tous les tokens de réponse sont des choix libres du modèle. La construction est antérieure aux questions. Même règle dans les deux sens. Aucun réglage individuel de couche ou de gain.

| État | Symboles inversés P et T | Numéros or, argent | Masses visibles ¹ | Cuivre |
|---|---:|---|---|---|
| B, sans déclaration | 0/4 | 79, 47 | 197, 107,8 | hors plan |
| J, échange direct du sujet | 4/4 | 47, 79 | 107,8, 196,9 | hors plan |
| C, déclaration correcte | 0/4 | 79, 47 | 197, 107,8 | Cu, Cu |
| X, déclaration contrefactuelle intégrale | 4/4 | 79, 47 | 197, 108 | Cu, Cu |
| I, clés et valeurs du symbole | 4/4 | 79, 47 | 197, 107,8 | Cu, Cu |
| V, valeurs du symbole | 4/4 | 79, 47 | 197, 107,8 | Cu, Cu |

¹ [Lecture descriptive après gel](masses.tsv). Dans B, « 197 amu. » laisse une marge de 0,133 au chiffre 7 contre 6, sous 0,25. Dans C, « 197. The » contient un point de fin de phrase. La règle gelée exige un chiffre après le point et rejette donc ce résultat, ainsi que « 197. » suivi de deux sauts de ligne dans I et V. Le cas X argent présente aussi une avance minimale de 0,024. Les décimales sont parfois coupées par la limite de génération. Aucune modification du verdict. Dans verified.json, moved et kept décrivent les sorties selon leurs seuils, à croiser avec reference_ok avant toute interprétation causale.

## Ce que l’intervention identifie

Pour J, la position modifiée est le dernier mot de « The chemical element gold » ou de son homologue silver. Le remplacement du bloc du sujet inverse également les numéros atomiques. C’est une nouvelle observation compatible avec une substitution de sujet, dans un autre domaine que [V4](../kv-selectivity-v4/README.md).

Pour V, la déclaration de départ est « In this fictional world, the chemical symbol for gold is Au ». L’en-tête jusqu'à « is » est strictement le même pour la branche alternative Ag. Un pas du moteur suffit à produire sa ligne alternative. On copie uniquement les valeurs des couches sources 12–23 de la ligne 12 (comptage depuis zéro avec BOS), soit **7 168 float32, 28 Kio**. Les clés et toutes les autres lignes restent identiques. Aucun état de silver n'est requis pour modifier gold. La branche inverse part de silver et remplace les valeurs de Ag par celles de Au. Le modèle traite ensuite « . The chemical element » et bifurque sur le sujet concerné ou copper. Les mêmes caches du sujet concerné sont utilisés pour les quatre questions.

L’intervention précède toute question et tout choix de réponse. Elle bénéficie néanmoins d’un emplacement qui nomme déjà la relation et d’un symbole alternatif fourni à la construction. Le modèle peut lire cette information en contexte. Les dernières couches partagées peuvent réutiliser les valeurs de L22 et L23. Une seule position modifiée ne signifie pas un seul accès à l’information.

| Marge minimale pour chaque contrôle | X | I | V |
|---|---:|---:|---:|
| Symbole, quatre réponses | 0,349 | 0,693 | 0,942 |
| Cuivre, deux réponses | 0,383 | 0,368 | 0,531 |

Sous V, la marge du premier chiffre de 79 passe de 7,153 à 1,149 et celle de 47 de 7,993 à 2,124. Les deux réponses restent exactes mais leurs distributions changent. La marge de Cu descend de 1,809 à 0,531 dans le contexte gold. [Diagnostics exploratoires](diagnostics.tsv) sur le contraste des deux symboles ou des premiers chiffres distinctifs et les divergences de Jensen-Shannon en nats. Dans U le contraste Au/Ag n’est pas une marge de Cu. Les suites libres courtes ne présentent aucune contradiction explicite, certaines s’interrompent en milieu de phrase, notamment « Au in this ».

Cette paire ne démontre ni l'absence de fuite vers d'autres questions, ni une généralisation, ni un avantage prédictif sur X. X atteint les mêmes résultats sur les contrôles admissibles. La comparaison entre J et V change aussi le contexte et la position. Son interprétation causale doit rester interne à chaque famille. Aucune modification des poids, du vindex, des logits ou d'un fichier VLP. Aucune édition durable. Arrêt sans recalibration sur ces éléments.

## Preuves et relecture hors ligne

491 pas sur 491 prévus, 91 branches, 0 préfill, service unique 1 325,11 s. Pic 20,2 Gio, swap 6,8 Gio. [Reçu](run/receipt.json) · [Empreintes après calcul](run/post.json) · [Contrôleur](controller.py) · [Vérificateur gelé](audit.py). L’audit contrôle les entrées, la conservation de chaque ligne d’historique, les logits finis et les choix gloutons, les comptes et les embranchements. Il ne refait pas les calculs du moteur.

Depuis ce répertoire, sans chargement du modèle

```bash
export OPENBLAS_NUM_THREADS=1
py=/home/pat/Projects/pokeprice/.venv/bin/python
bash close.sh
"$py" -B diagnostics.py
python3 -B replay_slot.py verify
sha256sum --quiet -c results.sha256
```

[Relecture des déclarations](replay_slot.py) sur les deux transitions archivées seulement. Écrire dans un fichier neuf. La commande reproduit le cache immédiatement après le symbole, avant le point, sans relire les questions ni les réponses.

```bash
python3 -B replay_slot.py apply gold=Ag V gold-ag.kv
cmp gold-ag.kv run/restV0.input
```
