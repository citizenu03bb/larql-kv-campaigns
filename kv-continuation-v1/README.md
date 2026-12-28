# KV-Continuation v1 · Clôture du 23 décembre 2026

**STOP_T1 vérifié.** Cinq des six prompts de découverte donnent le premier token commun attendu. La seconde formulation de Concord donne « the ». La condition d'admissibilité de la [section 4.1](protocol.md#41-admissibilité-native--lignes-0102) exigeait six réussites. La question causale reste ouverte. Aucune intervention sur le cache n'a été effectuée.

## Résultat primaire

Complétions brutes avec BOS, sans chat. La marge donne le logit de `▁New` (ID 1799) moins celui de son meilleur concurrent, après transformation native et avant température. Il fallait un premier rang unique et au moins +0,10 logit sur chaque ligne. Les décisions utilisent les valeurs non arrondies.

| Sujet | F1 · « The U.S. state whose capital is … is » | F2 · « In the United States, … is the capital of » |
|---|---:|---:|
| Trenton (A) | +4,5285 · rang 1 | +2,2166 · rang 1 |
| Concord (B) | +2,3477 · rang 1 | **−1,7393 · rang 3** |
| Albany (C) | +4,6926 · rang 1 | +2,5500 · rang 1 |

Sur `In the United States, Concord is the capital of`, les trois meilleurs logits sont `▁the` (506, 28,473888), `▁a` (496, 27,587391) et `▁New` (1799, 26,734632). Même en supprimant la marge minimale, le premier rang manquerait. Le [tableau descriptif](native.tsv) est une lecture après verdict des six vecteurs sauvegardés. Il ne modifie aucun critère.

Le premier choix varie entre deux formulations du même fait. Les deux articles en tête de F2 sont compatibles avec un démarrage de réponse différent. La suite n'a jamais été calculée. On ignore donc si le modèle aurait nommé le New Hampshire. Réciproquement, « New » en tête sur les cinq autres entrées ne démontre aucune réponse complète correcte. On ne peut attribuer la différence à un moment précis de récupération, à une ambiguïté géographique ou à une défaillance de liaison sujet–relation.

## Ce qui s'arrête

- Seule la ligne 01 de D a été exécutée. Six préfills terminés, 69 positions dont les BOS, zéro décodage et zéro échange KV. Aucun calcul de deuxième token, d'effet conditionnel, d'interaction ou de suite libre.
- H_S et H_P restent toutes deux non testées. La comparaison F1 seule, un préfixe « New » imposé ou le remplacement de Concord seraient des changements de protocole. Aucun n'a été fait.
- U et N de D et tous les prompts de Q ont seulement été contrôlés par les tokenizers. Les résultats d'inférence de Q n'existent pas. Les 106 appels non utilisés expirent. Aucune relance de v1.
- Recommandation méthodologique pour une éventuelle recherche distincte : décider avant le recueil si l'on étudie une réponse spontanée ou une continuation sous préfixe fourni. La deuxième cible permet de fixer le premier ID, mais ne répond pas à la question de l'amorçage spontané. Aucune nouvelle expérience n'est engagée.

## Validité et provenance

Les [stimuli](stimuli.tsv), le [budget](budget.tsv), le [protocole](protocol.md) et la [revue causale](identifiabilite.md) correspondent aux empreintes de la révision 0.1. Les 16 encodages ont été vérifiés indépendamment en Python et avec le chemin Rust de LARQL. Les tests sans poids couvrent trois tests Rust, neuf scénarios synthétiques et neuf corruptions rejetées. Les branches d'échange sont testées sur des données synthétiques seulement. Leur comportement sur le vrai modèle n'a pas été observé.

Le moteur provient du commit local `5f25c4984d7bb1cd5cf9464c39d77ae14ee5983d`, extrait dans une copie privée avec un [garde sur les sorties partielles](prefill-guard.diff) et un [nouvel instrument](kv.rs). Voir les [détails d'exécution](execution.md). Les 17 empreintes du Q4K, tokenizer compris, ont été vérifiées avant et après. Aucun patch, masque, poids modifié, publication ou changement de branche.

Un service CPU `larql-kvc-d-a9abdb2524`, invocation `d5774c2af70b45038e5db42b89866a83`, sortie 0. Durée de service 120,517 s, enveloppe mesurée 120,586 s hors contrôles de fichiers. Pics échantillonnés de 22 399 909 888 octets de RAM et 5 381 083 136 octets de swap. Aucun worker lourd restant au contrôle après sortie.

Le [contrôleur](controller.py) et le [vérificateur séparé](verify.py) concordent sur le verdict, les six argmax, les appels et leur ordre. Le second reconstruit les rangs et marges à partir des 6 × 262 144 logits f32 et contrôle les fichiers de cache. Cette double lecture des mêmes données n'est pas une réplication externe.

- [Décision du contrôleur](D/decision.json) · [Reconstruction indépendante](D/verified.json) · [Trace des appels](D/trace.jsonl)
- [Journal du service](D/run.log) · [Ressources](D/stats) · [Contrôle après exécution](D/post.json)
- [Instrument gelé](freeze.sha256) · [Manifeste des 20 fichiers de D](D.sha256) · [Manifeste de clôture](results.sha256)

Pour une vérification sans inférence depuis ce répertoire, sans démarrer de service :

```sh
sha256sum --quiet -c draft-0.1.sha256 design.sha256 freeze.sha256 sources.sha256 D.sha256 results.sha256
/home/pat/Projects/pokeprice/.venv/bin/python -B seal.py D
```
