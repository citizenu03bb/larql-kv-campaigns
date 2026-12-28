# Direction C · Quel bloc du cache fait basculer le deuxième token ?

**Projet de préenregistrement KV-Continuation v1, révision 0.1. Exécution suspendue.** La direction scientifique est approuvée. Le présent texte propose les stimuli, seuils et règles de décision. Aucun encodage de prompt, test du modèle, ajustement ou résultat nouveau. L'implémentation et l'exécution restent soumises à accord. MSV2 et R1 restent clos.

Le dossier comprend la [revue d'identifiabilité](identifiabilite.md), les [16 entrées exactes](stimuli.tsv) et le [registre des appels](budget.tsv). Les trois annexes font partie du plan. En cas d'incohérence, arrêter avant le chargement des poids et versionner la correction.

## 1. Question et hypothèses

Sur des réponses naturelles à deux tokens qui commencent par le même ID, quel remplacement suffit à faire choisir au modèle le **deuxième token de l'autre réponse** ? On intervient une fois, après la lecture du prompt et avant le calcul sur le premier token commun. La cible de l'étude est la décision suivante sur le Gemma 4 E4B Q4K local.

- **H_S** — Dans les deux sens, remplacer les K **et** V des positions du sujet suffit à transférer la décision. Remplacer celles de la suite du prompt a peu d'effet.
- **H_P** — Prédiction symétrique en faveur des positions après le sujet.
- **Autres résultats admis** — les deux blocs se compensent, la réponse dépend fortement de leur combinaison, une autre sortie gagne, un témoin reproduit le basculement ou les formes divergent. Le pilote peut ne départager aucune hypothèse.

On ne cherche ni couche, ni gain, ni vecteur. Aucun ajustement. D désigne la découverte, Q la confirmation conditionnelle sur une deuxième paire. Les prédictions et le code des deux phases sont fixés ensemble avant D. Une décision en D détermine seulement si Q est ouverte et quelle hypothèse elle doit reproduire.

## 2. Matériel proposé

| Phase | A | B | C, troisième issue | U, premier token différent |
|---|---|---|---|---|
| D · capitale → État | Trenton → New Jersey | Concord → New Hampshire | Albany → New York | Austin → Texas |
| Q · territoire → capitale | Puerto Rico → San Juan | Costa Rica → San José | El Salvador → San Salvador | New Zealand → Wellington |

Chaque phase a deux formulations F1 et F2. Le contraste principal porte sur huit prompts A/B. C est présent dans chaque forme. U n'intervient que dans F1. N désigne un prompt sans sujet spécifique par phase. Les quatre entrées U et N ont un premier token **fourni** lors du décodage de contrôle. Les douze entrées A/B/C doivent produire librement le premier token commun. Aucun résultat de U ou N ne compte comme réponse libre à deux tokens.

Les formulations F1 finissent juste après le sujet par ` is`. Les F2 laissent un segment plus long. La relation, la langue et le type de sujet sont constants à l'intérieur d'un contraste. Les formes partagent les mêmes faits. Q change aussi de relation, de premier token et de longueur de sujet. Un désaccord D/Q ne permet donc pas d'attribuer l'échec à l'un de ces changements.

Les faits cibles A/B sont nouveaux par rapport aux cas MSV2 examinés. L'expression « New York » du témoin Albany est aussi le début d'une ancienne cible artificielle (« New York City »). Ce témoin concerne une autre association. On ne suppose aucune nouveauté vis-à-vis du préentraînement. Les sujets et formes sont publics dans ce dossier. Seuls les résultats de Q restent réservés.

### Avant toute inférence future

1. **Geler le plan** et les deux TSV par empreinte. Les champs `*_ids` sont des attentes issues de la lecture du vocabulaire. Leur compatibilité dans les chaînes complètes n'est pas encore établie.
2. Après accord, contrôler sans poids les 16 chaînes exactes, UTF-8 NFC, sans saut de ligne ni espace terminal, complétion brute sans chat, `encode_prompt` et un seul BOS 2. Un espace ASCII précède chaque sujet et chaque réponse. Ajouter cet espace aux champs texte isolés du TSV pour l'encodage sans tokens spéciaux. Exiger l'égalité des ID attendus et des découpages complets. Pour N, les tirets signifient « absent ».
3. Vérifier `encode(prompt + " " + réponse) = encode(prompt) || native_ids` pour A/B/C/U. Vérifier la décomposition exacte du prompt en préfixe, sujet avec son espace initial et suffixe. À forme fixée, les ID et les positions absolues en tokens des deux segments extérieurs doivent être identiques entre A/B/C et U quand il existe. Les décalages en caractères ou en octets peuvent différer. Même longueur de sujet en tokens, aucune fusion à la frontière, suffixe non vide, aucun autre changement. Pour chaque branche U/N, vérifier aussi la concaténation avec le premier token fourni. Aucun remplacement de sujet, alias, correction d'accent, changement de modèle ou déplacement de frontière. Tout échec donne **STOP_STRUCTURE**, zéro inférence.
4. Fixer la table complète des ID, les bornes, le nombre exact de positions de préfill et les ID de terminaison. Geler par empreintes le code, le binaire, ses paramètres, l'environnement, le vérificateur indépendant et le manifeste avant toute observation. Tester alors, sans poids, la détection des erreurs de copie, du décalage d'une position, des compteurs erronés, des égalités aux seuils, des valeurs non finies et des inversions A/B ou S/P. Ces travaux ne sont pas inclus dans la présente préparation.

## 3. Contrat de calcul

- Vindex immuable `/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex`. Liaison `sha256-manifest:c53cc460e0809529289375db6a90d84d038586d7cc005f19e401c8264066987a`. Contrôler avant et après chaque phase la liste exacte des 17 fichiers et leurs empreintes, tokenizer compris, contre [le manifeste M2b](../../multitoken-span-emitter-v2/m2b-v1/model.sha256) d'empreinte `6d8af3293c01c40427639da104b98aeb5f92a94928b7a6aa98df5ff89411a22f`.
- Référence de lecture `5f25c4984d7bb1cd5cf9464c39d77ae14ee5983d`. Futur instrument de recherche isolé, sans modification des branches historiques. CPU Q4K, index natif, `predict_kquant_prefill`, `predict_kquant_decode_step` par étapes et `hidden_to_raw_logits`. Aucun changement de noyau entre cellules, aucune surcharge d'environnement LARQL, `M2B_LAYER` absent, aucun overlay, masque, hook ou décodage spéculatif. Ne pas réexécuter le programme M2b.
- Enregistrer à chaque appel les 262 144 logits f32 finis après normalisation et transformation native (softcap 30), avant température, masque ou softmax. Calculs des marges en f64 à partir des f32. Sélection gloutonne, plus petit ID en cas d'égalité. Toute victoire requise doit être unique. Une égalité au sommet impliquant la cible interdite d'un contrôle ne permet pas de conclure à la spécificité.

## 4. Déroulement d'une phase

Suivre [budget.tsv](budget.tsv) par ligne, puis dans l'ordre des formes et des bras indiqués. Pas de lot regroupant plusieurs prompts. Chaque seuil scientifique est lu à la fin de son groupe prévu. Toute défaillance mécanique ou de ressources interrompt immédiatement. Tant que les contrôles sont valides, terminer la matrice prévue de la phase sans choisir les cellules d'après leurs scores.

### 4.1. Admissibilité native · lignes 01–02

**01.** Préremplir A/B/C sur F1 puis F2. L'argmax de la dernière position donne le premier token. Chaque cache parent est figé **avant** d'y introduire ce token. Exiger sur les six prompts l'ID commun attendu, `1799` (« New ») en D ou `5054` (« San ») en Q, avec une avance d'au moins 0,10 logit sur tout concurrent. Sinon **STOP_T1** après six préfills.

**02.** Sur des copies des six caches natifs, traiter ce premier ID à la position absolue `n = longueur du prompt avec BOS`. Pour chaque ligne, le deuxième token libre doit être celui du TSV avec une avance d'au moins 0,25 logit sur le meilleur autre ID. Dans chaque forme, exiger aussi le contraste A/B `D₀ ≥ 2,00` défini en section 5. Sinon **STOP_T2**. Ces arrêts établissent une insuffisance du contrat d'entrée pour ce pilote. Ils ne réfutent ni H_S ni H_P.

### 4.2. Témoins de contexte · lignes 03–04

Préremplir U et N. Pour U, exiger en F1 la réponse native d'un token prévue dans la table, unique et distincte de l'ID commun. Sinon **STOP_U** avant la ligne 04. Pour N, conserver le premier argmax sans condition. Sur chacun de ces deux caches, fournir ensuite le même ID commun que sur A/B. Enregistrer toute la distribution suivante. UU mesure une continuation sous une amorce contraire à la réponse attendue. N décrit une préférence lexicale sans le sujet. Aucun des deux ne remplace le contraste apparié.

### 4.3. Intégrité de l'intervention · lignes 05–06

Pour une forme, partitionner les positions du prompt en `R = [0,i)`, `S = [i,j)` et `P = [j,n)`. R inclut BOS. S est exactement le sujet. P est le reste du **prompt**, sans token de réponse. Dans une cellule XY, S vient de X et P de Y. R reste celui du receveur et doit être identique bit à bit chez tous les donneurs utilisés dans la forme.

1. Vérifier les 42 couches exécutées, la carte des sources et les dimensions de chaque matrice. L0–23 portent les 24 paires K/V indépendantes. L24–41 relisent L22 ou L23 selon la carte native et restent à `None` dans le cache. Aucune duplication des sources partagées. Chaque matrice active a exactement n lignes. Imposer `n + 3 ≤ 512` et les fenêtres natives.
2. Pour les paires A/B, A/C, B/C et, en F1, A/U et B/U, vérifier avant intervention que S et P diffèrent chacun numériquement entre donneur et receveur sur au moins une coordonnée accessible. Cette exigence exclut les auto-copies, qui doivent rester identiques. Publier par couche et bloc les normes des différences K et V et les nombres de coordonnées différentes. Un seul bit de signe sur zéro ne suffit pas. Ne jamais exiger une différence à toutes les couches.
3. Copier ensemble K déjà tournées par RoPE et V finales, mêmes positions absolues, toutes les têtes et sources, sans rotation supplémentaire. Cloner profondément les parents. Vérifier octet par octet la provenance des lignes changées et conservées, les longueurs, l'absence d'alias et les empreintes des parents avant/après chaque branche. Le pas sur le premier token recalcule son embedding et ses entrées par couche. Aucun état résiduel du donneur n'est injecté. Vérifier une seule ligne ajoutée par source à chaque pas et la conservation des anciennes lignes.
4. **05.** Reconstruire AA et BB en passant S et P dans la même routine de copie depuis leurs propres parents, puis redécoder le premier token. **06.** Partir de A et remplacer S et P par ceux de B, puis effectuer le sens inverse. Exiger dans chaque cas l'identité binaire avec le cache attendu avant et après le pas et avec le vecteur complet de logits natifs correspondant. Ces huit décodages par phase vérifient la mécanique. Ils n'augmentent pas le nombre d'observations scientifiques.

Si un facteur est invariant, **STOP_FACTEUR**. Si les copies, le calcul, les relectures ou les traces sont invalides, **INVALIDE**. Les deux verdicts interdisent toute conclusion causale.

### 4.4. Mesures · lignes 07–10

- **07.** Depuis A, remplacer seulement S par celui de B pour BA et seulement P par celui de B pour AB. Les mêmes deux états réalisent les échanges inverses depuis B. Vérifier les deux descriptions par comparaison des lignes, sans second décodage.
- **08.** Depuis A puis B, remplacer S puis P séparément par le bloc correspondant de C. Produire CA, AC, CB, BC pour chaque forme.
- **09.** Même opération avec U en F1 uniquement. Produire UA, AU, UB, BU. Chaque cellule des lignes 07–09 traite une seule fois le premier token commun, sans re-préfill.
- **10.** Reprendre les vrais caches après ce pas, conservés aux lignes 02 et 07, et leurs argmax libres pour AA, BB, BA, AB. À partir du deuxième token sélectionné, produire au plus deux tokens libres supplémentaires, sans autre échange ni masque. Arrêter la branche à l'ID 1 ou 106, y compris si c'est le deuxième token. Conserver les ID, le texte et les répétitions. Cette très courte suite est descriptive et n'entre pas dans la décision principale.

## 5. Estimation et verdict gelables

Pour chaque forme séparément, a et b sont les deuxièmes ID de A et B. Soit `z_g(XY)` le logit de g après traitement du premier token dans XY.

```text
mXY = z_b(XY) − z_a(XY)
D₀  = mBB − mAA
u   = (mBA − mAA) / D₀
v   = (mAB − mAA) / D₀
I   = mBB − mBA − mAB + mAA
w   = I / D₀ = 1 − u − v
```

Publier tous les logits a/b/c, rangs, marges contre le meilleur concurrent et contrastes bruts. Ne pas borner u ou v à [0,1]. Le [raisonnement causal](identifiabilite.md) explique pourquoi le sens inverse de S vaut `1 − v` et celui de P vaut `1 − u`.

| Condition, pour chaque forme | H_S | H_P |
|---|---|---|
| Proximité des marges natives | `abs(u−1) ≤ 0,25` et `abs(v) ≤ 0,25` | `abs(v−1) ≤ 0,25` et `abs(u) ≤ 0,25` |
| Interaction rapportée au contraste | `abs(w) ≤ 0,25` | `abs(w) ≤ 0,25` |
| Gagnants BA puis AB | b puis a | a puis b |
| Avance de chaque gagnant sur tout autre ID | ≥ 0,25 logit | ≥ 0,25 logit |

**Spécificité obligatoire.** Dans CA, AC, UA, AU la cible interdite est b. Dans CB, BC, UB, BU c'est a. Appliquer sur toutes les cellules prévues, même celles du bloc supposé faible. Une seule cible interdite en tête ou à égalité en tête donne **NON_SPÉCIFIQUE**. Le second token de C peut gagner dans un échange avec C. Publier séparément maintien du receveur, transfert de c et autre sortie. UU et N ne sont pas des échanges et n'ont pas de cible interdite.

**Décision déterministe.** L'intégrité et l'admissibilité précèdent la spécificité, puis les seuils de la matrice. Les comparaisons utilisent les valeurs non arrondies. Les seuils sont des choix prospectifs pour ce pilote, sans calibration préalable ou garantie statistique.

| Situation | Verdict et suite |
|---|---|
| D échoue à une porte | Conserver son motif. Q non exécutée. |
| D valide, aucune même hypothèse sur F1 et F2 | **SANS_DOMINANCE_STABLE_D**. Q non exécutée. |
| D valide, même H sur F1 et F2 | Sceller H et les preuves, vérifier D sans modèle. Q reste conditionnelle à la validité de ce contrôle et à l'autorisation d'exécution. |
| Q inadmissible ou invalide | **CONFIRMATION_NON_ÉVALUABLE** avec motif. D reste exploratoire. |
| Q valide, témoin interdit, absence de dominance ou direction différente | **NON_CONFIRMÉ** avec motif. Aucune redéfinition de H. |
| D et Q valides, tous les témoins passent, même H sur les quatre contrastes | **DOMINANCE_S** ou **DOMINANCE_P** sur ces quatre contrastes et cet artefact seulement. |

Toujours fermer v1 après le verdict. Aucun choix de sous-groupe, nouvelle paire, couche de secours, ajustement de seuil, nouvelle graine ou relance. Un résultat mixte n'établit pas à lui seul un mécanisme distribué.

## 6. Budget exact et sorties anticipées

Un préfill est un appel sur un prompt entier, projection de la dernière position incluse. Il produit les logits du premier token. Un décodage est un appel sur un seul token et sa projection. Les copies, projections déjà incluses, empreintes et relectures de fichiers n'ajoutent aucune passe. Pas d'échauffement, d'essai de débit, de replay caché ni de calcul de référence supplémentaire.

| Groupe par phase | Préfills | Pas sur le premier token | Pas de suite, maximum | Appels cumulés si complet |
|---|---:|---:|---:|---:|
| 01–02 · A/B/C × 2 | 6 | 6 | 0 | 12 |
| 03–04 · U et N | 2 | 2 | 0 | 16 |
| 05–06 · copies et reconstructions | 0 | 8 | 0 | 24 |
| 07 · BA, AB × 2 | 0 | 4 | 0 | 28 |
| 08 · C × 4 × 2 | 0 | 8 | 0 | 36 |
| 09 · U × 4 | 0 | 4 | 0 | 40 |
| 10 · 4 branches × 2 formes × 2 pas | 0 | 0 | 16 | 56 |
| **D seule** | **8** | **32** | **16** | **56** |
| **D + Q au maximum** | **16** | **64** | **32** | **112** |

Soit **16 préfills et 96 décodages** au plafond. Hors terminaison ou arrêt anticipé, 112 appels produisent 112 vecteurs de 262 144 f32, soit 112 Mio de logits hors métadonnées et KV. Pour une phase ayant atteint la ligne 10, le coût réel est `40 + somme des pas libres réalisés sur les 8 branches`, chacun valant 0, 1 ou 2. STOP_T1 coûte 6 appels, STOP_T2 en coûte 12 et STOP_U en coûte 14 dans la phase concernée. Ajouter les appels effectivement consommés en D si Q est ouverte.

Pour le coût en positions, sommer les longueurs avec BOS des prompts effectivement préremplis, puis ajouter les décodages réalisés. Le total de positions de préfill dépend du futur encodage. Le plafond en appels ne dépend pas de cet encodage. Le registre d'exécution doit débiter chaque tentative avant l'appel, consigner sa fin et interdire le dépassement par ligne, phase et campagne. Tout reliquat expire.

## 7. Ressources et dossier de preuve

- Au plus deux services CPU transitoires séquentiels, un processus modèle par phase, GPU et réseau inutilisés. Budget de service par phase de 2 700 s, arrêt compris (`RuntimeMaxSec=2690`, `TimeoutStopSec=5`, marge 5 s). Plafond cumulé de 5 400 s. L'attente du verrou, le contrôle des fichiers hors service et la revue sans modèle sont séparés du temps de service. Un dépassement ou un arrêt forcé laisse des preuves partielles et interdit une reprise.
- Unité unique `systemd-run --user --wait --collect --pipe`, `MemoryHigh=22G`, `MemoryMax=24G`, `MemorySwapMax=8G`. Prendre le verrou partagé `/home/pat/Projects/larql-research/exploratory-natural-fact-edit/.heavy-model.lock` avant tout service, le garder jusqu'à la sortie. Vérifier sur l'hôte l'absence de processus lourd concurrent avant/après, au moins 20 Gio disponibles et 8 Gio de swap libre avant départ. Suivre PID, consommation et pics RAM/swap, durée, sortie et journal. Ne pas démarrer en cas de doute.
- Prévoir un répertoire neuf et privé par phase, hors des archives MSV2. Conserver les fichiers gelés, sources et révisions, configuration et commandes, table des prompts et offsets, ordre des appels, parenté, cartes de sources, caches parents et copies pré/post-échange, contrôles d'intégrité, vecteurs complets par pas, ID choisis/fournis, arrêts et motifs. Inclure les échecs et les lignes absentes avec raison. Aucun artefact d'édition.
- Vérification séparée sans modèle à partir des fichiers bruts. Reconstituer chaque cache hybride depuis les parents, vérifier les octets et la conservation des lignes, les identités de replay, les décomptes, les argmax, les marges, les contrastes et le verdict. Sceller le rapport et les empreintes de D avant tout accès aux résultats de Q. Une double implémentation du calcul sur les mêmes données ne constitue pas une réplication indépendante.

**Conclusion permise.** Pour ces prompts admissibles, remplacer un bloc de cache donné conduit ou non à la décision opposée, sous les contrôles déclarés. Aucune conclusion sur une édition persistante, l'intégralité d'un fait stocké, l'instant où la réponse devient disponible ou la cohérence à long terme.
