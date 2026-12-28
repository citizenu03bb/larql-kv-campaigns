# KV-Continuation v2 · Préenregistrement prospectif, 24 décembre 2026

**Objectif.** Trouver une intervention temporaire qui fait choisir au décodeur la suite du nom d'un autre sujet. Premier ID fixé par construction. Aucun masque sur le deuxième token, aucune addition aux logits, aucun poids changé. La capacité à amorcer toute la réponse reste un critère séparé. V1 reste close à STOP_T1.

## Population finie et budget

Les chaînes et les positions sont dans inputs.json. D reprend les cas exposés en v1 en réimportant les six états archivés à la fin du prompt, avant traitement de New. Q utilise les faits planifiés en v1 mais jamais évalués. R et S sont deux paires supplémentaires sans présélection par logits. La différence entre v1 et v2 est délibérée. On fournit systématiquement t1 même si le préfill aurait choisi un autre token. Les groupes sont tous évalués pour distinguer échec d'une forme, transfert local et généralisation. Pas de filtrage par résultats. Tout le plan est fixé avant le premier calcul.

| Groupe | t1 | A | B | C | U (forme 1) |
|---|---|---|---|---|---|
| D · découverte | New | Trenton, Jersey | Concord, Hampshire | Albany, York | Austin |
| Q · transfert | San | Puerto Rico, Juan | Costa Rica, José | El Salvador, Salvador | Nouvelle-Zélande |
| R · transfert | North | Raleigh, Carolina | Bismarck, Dakota | Austin | — |
| S · transfert | South | Johannesburg, Africa | Seoul, Korea | Lima | — |

Deux formes par groupe. Le segment après le sujet a un seul ID dans la première, plusieurs dans la seconde. Un sujet est le bloc des positions variables, incluant la sous-chaîne tokenisée avec son espace initial. C est un troisième sujet à réponse compatible avec t1 pour D/Q. U et les C de R/S testent l'effet d'un mauvais donneur hors amorce. Une sortie aberrante sur ces derniers est interprétée prudemment. La répétition du sujet Salvador rend une copie lexicale possible. Le témoin n'établit pas à lui seul un rappel de connaissances.

**Budget exact.** Plan prospectif ordonné dans plan.json. 26 parents dont six imports sans modèle, 20 nouveaux préfills (187 positions avec BOS), 26 pas de référence sur t1, 16 contrôles mécaniques, 48 échanges X plus 8 échanges X avec U, 48 échanges L et 24 échanges T. Total avant suites 170 décodages. Au plus 64 pas libres, deux après chaque deuxième token de AA, BB, XBA et XAB, arrêt à 1 ou 106 inclus. Soit au plus 234 décodages, 254 appels et 421 positions. Les branches libres s'arrêtent à EOS sans réaffectation. Un service CPU systemd, 5 400 s arrêt compris, verrou lourd global, 22/24/8 Gio, un worker E4B. Aucun téléchargement, aucun autre modèle. Aucun essai supplémentaire par ajustement de seuil ou de prompt dans cette campagne.

## Interventions sur le cache

Même modèle natif Q4K et chemin de calcul de v1, même tokenizer, noyaux et 17 empreintes vérifiées avant et après. Noms XY en ordre des deux blocs. Le préfixe avant le sujet est conservé et identique. Un échange applique K après RoPE et V ensemble aux mêmes positions absolues dans les 24 sources uniques. L24–41 restent partagées. Le calcul du premier token fourni peut reconstruire la réponse. Il n'y a pas d'injection de l'état de sortie du donneur.

| Famille | Premier bloc | Second bloc | Motivation |
|---|---|---|---|
| X, principale | positions du sujet | tout le reste du prompt après le sujet | lecture de l'entité contre propagation au contexte |
| T, secondaire | sujet à avant-dernière position incluse | dernière position | importance de la frontière de réponse, forme 2 seulement car T=X en forme 1 |
| L, secondaire | toutes les positions depuis le sujet pour les sources L0–11 | mêmes positions, sources L12–23 | construction précoce ou tardive du cache, partage ultérieur inclus |

Les six cellules BA, AB, CA, AC, CB, BC par coupe forment avec AA, BB, CC la matrice 3×3 complète. Les quatre cellules U sont UA, AU, UB, BU. Le contrôle de copie de A sur A et de reconstruction de B depuis A doit rendre les vecteurs complets et caches de référence à l'octet près. Aucune indépendance supposée entre cellules, formes ou coupes. Une intervention change le cache, pas l'identité réelle du sujet. Les états hybrides peuvent être hors distribution.

## Décisions

Chaque forme reçoit son verdict, même lorsque la condition native de v1 échoue. Utiliser les logits natifs f32 avant température, comparés en f64, argmax avec plus petit ID en cas d'égalité. La marge de g est son logit moins celui du meilleur rival sur tout le vocabulaire.

1. **Référence conditionnelle.** a et b sont les deuxièmes ID de A et B. Exiger que AA et BB choisissent a et b avec marge ≥0,25 et D0=mBB−mAA ≥2, où m=z_b−z_a. Sinon noter non admissible et compter l'échec dans les totaux. On conserve les cellules diagnostiques, aucune substitution. Rapporter séparément les décisions spontanées sur t1, t1 premier avec marge ≥0,10, et l'exactitude du deuxième ID avec t1 fourni. Pas d'alias pour José.
2. **Transfert fonctionnel bidirectionnel.** PREMIER si BA produit b et AB produit a, chacun avec marge ≥0,25. SECOND si BA produit a et AB produit b aux mêmes marges. La référence doit être admissible. Sinon aucun. Il faut donc que le seul bloc désigné change le choix dans les deux sens et que son complément laisse la réponse du receveur. Deux lectures d'un hybride ne comptent qu'une fois.
3. **Spécificité observable.** Refuser la qualification spécifique si un contrôle de remplacement isolé depuis A donne b en tête ou à égalité, ou depuis B donne a. Vérifier les deux blocs et tous les donneurs prévus pour la coupe. Un témoin C donnant sa propre réponse n'est pas une fuite vers la cible opposée. Conserver les transferts bruts même en cas de veto.
4. **Dominance quantitative stricte.** En plus d'un transfert spécifique, appliquer les seuils v1. u=(mBA−mAA)/D0, v=(mAB−mAA)/D0, w=(mBB−mBA−mAB+mAA)/D0. Exiger abs(w)≤0,25, et (u,v) à distance maximale coordonnée par coordonnée de 0,25 du couple (1,0) pour PREMIER ou (0,1) pour SECOND. Ne pas tronquer les dépassements. Les diagnostics sont conditionnels à t1 et ne certifient pas v1.
5. **Portée du résultat.** Pour chaque famille et chaque niveau, une paire réussit si toutes ses formes distinctes réussissent pour le même bloc. Pour T il n'y a qu'une forme distincte, donc aucune réplication entre formes. Une règle de découverte est fixée par D seul. Rapporter séparément le nombre de paires Q/R/S qui reproduisent cette direction, sans sélection. Succès transversal uniquement si 3/3 et D. Une réussite locale reste locale. Si D ne désigne rien, toute régularité des autres groupes reste exploratoire. Les coupes secondaires ne remplacent jamais le verdict principal. Les queues libres de X et les choix spontanés de t1 n'interviennent pas dans ces seuils.

## Exécution et vérification

Utiliser le binaire Rust v2 relié aux bibliothèques gelées de v1 (build.sh), l'encodage revérifié et le plan non adaptatif. Chaque appel est débité avant dispatch. Arrêt immédiat sur erreur technique détectée, dépassement, perte de contrôle d'un parent, échec de replay ou de provenance. Un second programme reconstruit hors modèle le calendrier, les sources et blocs copiés, les différences effectives pour chaque facteur, les replays et les décisions. Invalider en cas de désaccord ou de facteur invariant. Aucun résultat intermédiaire ne détermine de branche, sauf fin de séquence et sécurité. Les refus scientifiques ne sont pas des erreurs de calcul. Préserver les données de tous les groupes, y compris les résultats négatifs. Aucun changement de modèle, patch ou de branche Git.
