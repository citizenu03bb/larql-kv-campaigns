# V5 · Peut-on déplacer le pays tout en gardant la ville ?

**Verdict du 28 décembre 2026. Aucune des trois études ne satisfait la sélectivité bilatérale préenregistrée.** Des valeurs modifiées sans déclaration préalable changent les réponses de pays. Elles déplacent aussi les rivières et les codes d’aéroport. La conservation des initiales et celle des coordonnées d’un espace appris sur les exemples ne suffisent pas à établir la conservation sémantique du sujet.

## Ce qui a été réellement testé

Chaque ville occupe un seul token après le même préfixe BOS et « The city of ». C’est la seule position modifiée avant les questions. Les états du receveur servent sans correction aux deux questions ouvertes de pays, à la rivière, au code IATA et à l’initiale. Les réponses sont gloutonnes depuis zéro. Les clés restent intactes dans les méthodes principales. Les 7 168 valeurs visées appartiennent aux couches sources 12 à 23. Le partage de cache permet des lectures ultérieures. Aucun changement de poids, de vindex, de logits ou de VLP. Les méthodes de V5 et V5b reçoivent le sens de la transition, celles de V5c le déduisent de l’état du sujet.

| Étude et hypothèse principale | Changement de pays | Rivières et codes préservés | Initiales préservées |
|---|---|---:|---:|
| [V5](kv-direction-v5/README.md), D de V4 limitée aux valeurs | Glasgow et Philadelphia, 4/4 en lecture libre, 3/4 au seuil | 1/4 | 2/2 |
| [V5b](kv-centroid-v5b/README.md), moyenne de seize villes | Liverpool et Minneapolis, les quatre réponses vont dans le sens visé mais les deux sondes bilatérales sont inadmissibles | 0/4 | 2/2 |
| [V5c](kv-reflection-v5c/README.md), réflexion autour du milieu | Newcastle change, Cincinnati garde USA sur Country. Sovereign state inadmissible | 2/4, tous sur le sujet dont le pays reste inchangé | 2/2 |

Pas de moyenne commune. Les trois études sont successives, avec des constructions, sujets et références différents. La première a dix références admissibles. Dans la deuxième, Minneapolis donne USA à +0,048 et commence l’autre réponse par Minnesota. Dans la troisième, Cincinnati commence la seconde réponse par Ohio. Une lecture plus souple après observation serait exploratoire. Les contrôles de signe inverse et de contraste à pays mélangés ne produisent aucun veto. Ils ne suffisent pas à démontrer une spécificité générale.

## Deux résultats utiles pour décider de la suite

1. **L’effet sur le pays survit à la suppression de la composante K.** Sous V5, les clés seules ne changent aucune réponse. Préserver la norme des valeurs de chaque tête remonte le transfert à 4/4 au seuil sans restaurer les rivières ni le code de Glasgow. L’élargissement de la moyenne remplace SEA par ATL sur Liverpool. Ces codes coïncident avec des villes de construction, sans preuve suffisante d’une copie depuis une ville précise.
2. **L’identité linéaire et les réponses caractéristiques divergent.** Même quand on préserve à moins de 6 × 10⁻⁸ les projections sur les quatorze directions de variation dans les deux pays, Newcastle perd la Tyne et NCL. Pour Cincinnati, viser le centre britannique au lieu de refléter la coordonnée fait passer USA à United Kingdom et conserve Ohio River et C. CVG devient CIN. La marge de Ohio descend de 8,54 à 0,85. C’est une dissociation locale incomplète. Aucun cas de changement du pays sur une question bilatéralement admissible ne préserve simultanément rivière, code et initiale aux marges requises dans ces trois panels.

## Preuves et arrêt

Les trois dossiers contiennent les protocoles, plans, règles gelées, logits, caches, vérificateurs, empreintes et exemples d’application sans modèle. 469 + 451 + 439 = **1 359 décodages**, 169 branches, zéro préfill nouveau. Environ 40 min 35 s cumulées de service R2, hors vérifications. Verrou exclusif et plafonds 22/24/8 Gio. Les trois audits reconstruisent les entrées, les historiques et les décisions. Ils ne recalculent pas l’intégralité du moteur. Les trois outils autonomes reproduisent 100 entrées modifiées au total, sans inférence.

Les panels sont clos. Les données justifient d’arrêter le réglage de la moyenne globale sur ces exemples. Une nouvelle hypothèse devrait mesurer directement la contribution de chaque composante aux questions de pays et aux propriétés à protéger, sur des sujets de construction séparés. Une intervention dépendant de la question changerait la revendication scientifique. Conserver un état commun antérieur aux questions reste essentiel.
