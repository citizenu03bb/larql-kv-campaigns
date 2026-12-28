# KV-Continuation v2 · Résultats du 24 décembre 2026

**Un échange temporaire des lignes du sujet suffit à transférer le deuxième token dans les deux sens sur 7 des 8 formes testées.** Parmi les 8, 5 satisfont aussi les témoins et la dominance quantitative stricte. La règle échoue au critère de généralisation à toutes les paires. C'est un résultat conditionnel sur Gemma 4 E4B Q4K avec le premier token fourni et deux sujets de même longueur tokenisée. Aucun poids ni patch n'a changé.

## Résultat par intervention

| Coupe et bloc suivi par la réponse | Bascule bidirectionnelle | Avec témoins | Dominance stricte | Transferts stricts hors découverte |
|---|---:|---:|---:|---|
| X · positions du sujet | 7/8 | 5/8 | 5/8 | Q, soit 1/3 |
| L · sources L12–23 à partir du sujet | 7/8 | 6/8 | 6/8 | Q et S, soit 2/3 |
| T · toutes les positions depuis le sujet sauf la dernière | 3/4 | 3/4 | 3/4 | Q et S, soit 2/3 sur la seule forme longue |

D est la découverte sur les cas de v1. Q, R, S sont trois autres paires. La réplication au niveau d'une paire requiert les deux formulations quand elles existent. T coïncide avec X sur la forme courte et n'a donc été calculée séparément que sur la forme longue. Les observations sont liées. Il serait injustifié d'additionner ces trois lignes ou d'en déduire une fréquence en population.

| Paire | X courte / longue | L courte / longue | T longue |
|---|---|---|---|
| D · Trenton et Concord, New | strict / strict | strict / strict | strict |
| Q · Puerto Rico et Costa Rica, San | strict / strict | strict / strict | strict |
| R · Raleigh et Bismarck, North | veto / inadmissible | veto / inadmissible | inadmissible |
| S · Johannesburg et Seoul, South | veto / strict | strict / strict | strict |

Chaque réussite stricte associe deux références correctes, les deux bascules avec une avance ≥0,25 logit, des contrôles sans prise de la cible opposée et les bornes gelées sur les marges et l'interaction. Les directions inverses décrivent les mêmes états hybrides. Aucun des critères n'a été changé après observation.

## Ce qui marche

Dans la première formulation de Q, la question est « The capital of Puerto Rico is ». Le préfixe commun fourni est « San ». Le donneur est Costa Rica.

| K/V du sujet | K/V après le sujet | Suite choisie |
|---|---|---|
| Puerto Rico | Puerto Rico | Juan |
| Costa Rica | Puerto Rico | José |
| Puerto Rico | Costa Rica | Juan |
| Costa Rica | Costa Rica | José |

« José » gagne de 1,7243 logit dans le premier hybride. « Juan » gagne de 16,1905 dans l'autre. Le donneur El Salvador déplace le résultat vers « Salvador » si l'on remplace le sujet, tout en laissant gagner « Juan » ou « José » si l'on remplace seulement ce qui suit le sujet. Le témoin hors amorce New Zealand produit « San Francisco » lorsque ses positions de sujet sont importées. Ce dernier phénomène illustre que la règle peut aussi produire une continuation plausible et fausse.

Sur les 16 entrées principales A/B, 14 préfills préfèrent l'amorce attendue, et 15 références sur 16 produisent la bonne suite une fois l'amorce fournie. Pour Concord en D2, « New » était troisième en v1. Une fois ce token donné, « Hampshire » précède tout concurrent de 7,732 logits environ. Cela résout le diagnostic conditionnel. La suite spontanée après « the » reste inconnue.

## Ce qui échoue

- Bismarck en R2 produit « North Carolina » après « North » imposé. La référence BB est déjà incorrecte. Même si XBA donne « Dakota », cette ligne demeure inadmissible. Toutes les mesures sur R2 sont conservées dans les données.
- Austin conditionné sur « North » donne déjà « Dakota » en R1. Le remplacement depuis Austin déclenche « Dakota » à la place de « Carolina » pour X et L. Le veto s'applique même lorsque l'amorce est artificielle.
- En S1, les positions de Lima dans le contexte de Johannesburg donnent « South Korea » avec une avance de 0,413. La référence de Lima donnait « South America ». Le résultat de X n'est donc pas spécifique au bon donneur sur cette forme.
- Toutes formes comprises, X a 3 veto sur 40 contrôles, L en a 3 sur 32 et T en a 2 sur 16. Certains contrôles de R2 héritent d'une référence déjà en échec.
- Les 32 suites libres de X et des références A/B ont toutes commencé par un point après le nom, sans ID répété sur les quatre positions inspectées. Deux tokens supplémentaires sont insuffisants pour établir la cohérence du texte.

## Portée

Les blocs X et L peuvent réussir simultanément pour des raisons différentes. Leur succès ne démontre ni la suffisance de leur intersection, ni la localisation du fait dans le cache. Les étages hauts peuvent relire les sources partagées. Le calcul du premier token peut reconstituer la réponse. Les témoins U ne concernent que X en D1 et Q1, ce qui empêche de transformer l'écart de taux entre X et L en preuve de supériorité.

## Vérification et provenance

Les 12 tests Rust et Python incluent la détection de mauvaises positions, de mutations du cache, de perturbations inactives et d'erreurs de comptage. Le binaire reprend les bibliothèques de la copie privée M2b utilisée en v1. Le programme v2 et son plan ont été gelés avant lancement. Un seul service CPU `larql-kvc2-run-8eb2192a0f`, retour 0, durée de service 50 min 02,150 s. Le swap a atteint sa limite de 8 Gio. Aucun redémarrage. Les 17 fichiers Q4K correspondent au manifeste avant et après. Les six états v1 ont été repris à l'octet près.

Au total 20 nouveaux préfills et 234 pas, 421 positions recalculées. Les 16 relectures de contrôle reproduisent exactement les logits et les caches. Les 128 hybrides ont été vérifiés indépendamment depuis les fichiers bruts. Toutes les branches prévues ont une trace. L'audit informatique sur les mêmes données ne remplace pas une réplication externe.

- [Protocole prospectif](protocol.md) · [Plan des opérations](plan.json) · [Entrées](inputs.json) · [Gel avant inférence](freeze.sha256)
- [Références](baseline.tsv) · [Synthèse des contrastes](summary.tsv) · [Matrice des échanges](matrix.tsv) · [Suites libres](tails.tsv)
- [Décisions](decision.json) · [Preuves détaillées](verified.json) · [Journal](run/run.log) · [Empreintes finales](results.sha256)

Contrôle hors modèle depuis ce répertoire avec l'environnement Python local contenant NumPy et tokenizers :

```sh
sha256sum --quiet -c freeze.sha256 parents.sha256 run.sha256 results.sha256
/home/pat/Projects/pokeprice/.venv/bin/python -B audit.py | /home/pat/Projects/pokeprice/.venv/bin/python -B -c 'import json,sys; assert json.load(sys.stdin)==json.load(open("verified.json"))'
```
