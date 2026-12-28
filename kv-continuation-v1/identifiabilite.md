# Revue critique · Que permet d'identifier un échange KV ?

**Avis.** Le [protocole](protocol.md) permet une comparaison causale locale des entrées du décodeur à un instant donné. Il ne permet pas de localiser l'endroit où le fait a été appris ou récupéré. Je conserverais l'expérience avec cette limite inscrite dans le verdict.

## 1. La cible causale

Pour une forme et un artefact fixés, le préfill produit des blocs de cache R (avant le sujet), S (sujet), P (après le sujet). S et P sont des ensembles de lignes K et V couvrant les couches sources. Les lettres indiquent une position dans le texte, sans présumer du contenu sémantique de ces lignes.

```text
Sujet A ou B ──→ S ──┐
      │              ├──→ traitement du premier ID commun ──→ logits du deuxième ID
      └────────→ P ──┘                     ↑
                               R, position et calcul fixés
```

Le schéma représente l'interface au moment de la reprise. Pendant le préfill causal, les positions de P peuvent déjà avoir lu les positions de S. Même si les ID de P sont identiques, leurs représentations contextualisées peuvent donc différer. On remplace des lignes **déjà calculées**, sans recalculer la fin du prompt.

Soit `f(R,S,P,t₁,n)` le contraste entre les logits b et a à la sortie du décodeur. L'effet de remplacer S_A par S_B, en gardant P_A, vaut exactement

```text
f(R,S_B,P_A,t₁,n) − f(R,S_A,P_A,t₁,n) = mBA − mAA.
```

Les autres contrastes se définissent de même. Les quatre sorties peuvent être observées par interventions déterministes. Aucune hypothèse statistique sur la distribution des prompts n'est nécessaire pour calculer ces différences sur les entrées retenues. Une interprétation en termes de **médiation naturelle** exigerait beaucoup plus. Rien ne garantit qu'une séquence de texte puisse produire BA ou AB.

## 2. Deux hybrides, quatre lectures

| Remplacement | Depuis A vers B | Depuis B vers A, orienté vers A |
|---|---|---|
| S seul | `(mBA − mAA)/D₀ = u` | `(mBB − mAB)/D₀ = 1 − v` |
| P seul | `(mAB − mAA)/D₀ = v` | `(mBB − mBA)/D₀ = 1 − u` |

Les entrées de BA s'obtiennent soit en changeant S depuis AA, soit en changeant P depuis BB. Même constat pour AB. Les quatre lectures ont seulement deux degrés de liberté une fois les extrêmes fixés. Une répétition des calculs inverses testerait la reproductibilité technique. Elle ne doublerait pas l'échantillon.

Une moyenne des deux sens pour chaque bloc donnerait deux nombres dont la somme vaut **toujours 1**. Présenter cette somme comme une partition empirique de l'information serait trompeur. Les marges peuvent dépasser les extrêmes natifs ou évoluer dans le mauvais sens. D'où les intervalles bilatéraux, le rapport d'interaction et les gagnants contre **tout** le vocabulaire.

| Profil algébrique idéal, sans données | Lecture admise |
|---|---|
| `u=1, v=0` | Le contraste suit S sur les deux fonds. Il faut encore contrôler l'argmax et les témoins. |
| `u=0, v=1` | Le contraste suit P sur les deux fonds, avec les mêmes réserves. |
| `u=v=0,5` | Les deux marges hybrides sont intermédiaires. Plusieurs mécanismes restent compatibles. |
| `u=v=0` ou `u=v=1` | Les deux hybrides privilégient le même extrême. L'interaction est forte. |
| Un troisième ID gagne malgré un bon rapport | Le contraste a/b a changé sans transfert de la réponse demandée. |

L'interaction `w = 1 − u − v` est une fonction des deux mêmes valeurs. La borne sur w ajoute une contrainte de stabilité au changement de fond, sans fournir une nouvelle preuve indépendante.

## 3. Menaces et limites des contrôles

| Risque | Protection prévue | Incertitude résiduelle |
|---|---|---|
| Un facteur ne modifie aucun état, comme les historiques M2b | Différences numériques S et P contrôlées avant transplantation, lignes accessibles, provenance complète | Une différence physique peut être ignorée par l'attention. Une réponse inchangée n'établit pas l'absence d'information. |
| Position, RoPE, cache tronqué, partage de couches | Même n et mêmes indices, copie conjointe K/V déjà transformées, fenêtres vérifiées, 24 sources uniques | Un effet du bloc ne sépare ni K de V, ni les couches, ni les têtes. |
| État caché additionnel ou erreur de branche | Décodeur natif identique, même ID reçu, copies profondes, replay et remplacement intégral vers l'autre parent | Une reconstruction intégrale doit reproduire le donneur par construction. Sa réussite valide l'outil, sans localiser le calcul. |
| Combinaison de caches incompatible avec une histoire naturelle | Deux sens, gains signés, autres gagnants, témoins C et U, deux formulations | Aucune de ces vérifications ne prouve que l'hybride appartient à la distribution naturelle. Les facteurs peuvent agir par conflit ou suppression. |
| Une amorce suffit par fréquence lexicale | A/B/C répondent naturellement avec le même premier ID et des suites différentes. N montre une préférence sans sujet précis. | L'admissibilité exclut déjà l'explication « le premier ID détermine seul la suite » sur cet échantillon. N diffère en longueur et en contexte. Il ne mesure pas un effet pur de l'absence de sujet. |
| Toute perturbation favorise la cible opposée | Pour chaque receveur, remplacer le même bloc par celui d'une troisième association C. U teste en F1 un autre premier ID natif. Veto si la cible opposée gagne. | C reste de même relation. U est hors de son amorce native. Les normes des perturbations ne sont pas appariées. Ces témoins peuvent réfuter une attribution spécifique sans en apporter la preuve exhaustive. |
| Copie lexicale ou simple collocation | Aucune cible a/b ne figure dans son sujet. Deux familles d'associations et deux formulations. | En Q, El Salvador contient déjà l'ID 43644 de Salvador. Une victoire de c peut provenir d'une copie. Elle ne démontre aucun rappel factuel. |
| Hausse du contraste par inhibition de l'autre candidat | Logits complets, variation séparée de chaque candidat, marge sur le meilleur concurrent et suite libre | Même une hausse du logit gagnant ne distingue pas un rappel d'une recombinaison au pas courant. |
| Effet de la taille des blocs | Nombre de positions et normes de changement par couche à publier | S et P ont des tailles différentes. On compare leur remplacement intégral, sans conclure à une efficacité par position ou par unité de norme. |
| Sélection et transfert | Liste close, aucun remplacement, confirmation bloquée jusqu'à vérification de D, aucune moyenne de rattrapage | Deux paires de faits, même auteur, même artefact. Quatre contrastes corrélés ne donnent ni taux de réussite en population ni réplication externe. |

## 4. Le point qui resterait ouvert même en cas de réussite

Une dominance de P serait compatible avec une propagation de caractéristiques du sujet vers les positions suivantes **et** avec une réponse déjà préparée. Une dominance de S serait compatible avec une nouvelle consultation au moment de traiter le premier token. Dans les deux cas, le calcul sur ce token peut construire ou reconstruire la réponse. Aucune mesure avant et après sa formation n'est prévue ici.

Le pilote ne permet donc pas de dater la disponibilité de la réponse, de distinguer clé d'accès et valeur stockée, ou de certifier la permanence d'une édition. Il répond à une question plus étroite et réfutable sur la dépendance de la prochaine décision à deux parties précises du cache.

## 5. Appuis techniques vérifiables

Inspection statique du commit `5f25c498`. Les liens pointent sur le worktree historique, à préserver.

- [Encodage de prompt et BOS](../../../larql.worktree/m2b-v1/crates/larql-inference/src/tokenizer.rs#L92).
- [Préfill, K après RoPE et V finales](../../../larql.worktree/m2b-v1/crates/larql-compute/src/kquant_forward/cached.rs#L164) et [pas de décodage, entrées par couche et sources partagées](../../../larql.worktree/m2b-v1/crates/larql-compute/src/kquant_forward/cached.rs#L231).
- [Fenêtre de lecture](../../../larql.worktree/m2b-v1/crates/larql-compute/src/attention/decode/gqa_step.rs#L7) et [transformation des logits](../../../larql.worktree/m2b-v1/crates/larql-compute/src/forward/predict/raw.rs#L24).
- [Précédent M2b, limites du facteur historique](../../multitoken-span-emitter-v2/m2b-v1/README.md#L18) et [contrôles d'empreinte et de copie](../../../larql.worktree/m2b-v1/crates/larql-lql/examples/m2b.rs#L27).
