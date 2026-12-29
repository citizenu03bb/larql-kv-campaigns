# Contraste natif cible — symbole changé, identité non préservée

21 octobre 2026. **23/23 forwards terminés et vérifiés**, code de sortie 0. Quinze passes initiales puis huit tokens de continuation. Le journal systemd atteste 17 min 31,765 s, 22G de pic mémoire et 3,1G de swap ; plafonds 22G/24G/8G et 30 minutes respectés. Aucun worker restant à la clôture.

La question cible demande le symbole de l'hydrogène et une explication de ce qu'est un symbole chimique. Le donneur a exactement les mêmes 31 tokens, sauf hydrogen→helium au token 14. Les six tokens de réponse `In chemistry, $\text{` sont fournis dans tous les essais : il ne s'agit pas d'une génération entièrement libre depuis le prompt.

Intervention temporaire après L21 : différence des captures donneur moins cible, appliquée au token « symbol » (17), au token « hydrogen » (14), ou au segment 14..24. Le forward calcule normalement les couches et caches suivants. Gains exploratoires 1, 2, 4, 8 ; aucun changement des poids ni patch .vlp persistant.

## Résultats du symbole

Baseline cible H, donneur He. Replay historique de la baseline bit à bit ; contrôle gain zéro bit à bit.

| Intervention | Symbole | Marge He − H |
|---|---|---:|
| relation-gain1 | H | -17.69336 |
| entity-gain1 | He | +11.49983 |
| entity-relation-gain1 | He | +12.31189 |
| relation-gain2 | H | -18.01808 |
| entity-gain2 | He | +19.46988 |
| entity-relation-gain2 | He | +20.60350 |
| relation-gain4 | H | -18.15211 |
| entity-gain4 | He | +19.17976 |
| entity-relation-gain4 | He | +20.31885 |
| relation-gain8 | H | -17.29992 |
| entity-gain8 | He | +12.52797 |
| entity-relation-gain8 | He | +13.42689 |

Huit candidats sur douze choisissent He : les groupes contenant le token d'entité aux quatre gains. Le seul token de relation testé reste H. Les amplitudes des groupes ne sont pas normalisées entre elles : normes L21 du delta à gain 1, relation 9,31269 ; entité 31,08243 ; segment 44,96181. Ne pas inférer une séparation causale générale entité/relation de cette comparaison.

## Continuation du candidat sélectionné

Sélection annoncée avant observation : premier He, par gain croissant puis ordre relation/entité/segment. Candidat retenu : entité seule, gain 1, marge +11,49983. Huit tokens ensuite générés librement avec la même intervention :

> In chemistry, $\text{He}$ is the symbol for helium, and

Le candidat sélectionné ne préserve pas l'identité demandée : la réponse parle d'hélium. **Ce n'est pas une édition réussie du symbole de l'hydrogène.** Les continuations des sept autres candidats He n'ont pas été testées ; ne pas leur attribuer ce même résultat sans mesure. Aucune reformulation ni autre élément témoin testé dans cette série.

## Vérification et limites

Le vérificateur indépendant confirme la différence d'un seul token entre donneur et cible, les captures de référence, le calcul du contraste, les douze applications L21 exactes, les formes/valeurs finies, les 23 argmax, l'ordre de sélection et la chaîne greedy de continuation. Les requêtes de continuation conservent exactement le delta et le gain sélectionnés. Elles n'ont pas de captures baseline appariées à chaque entrée plus longue ; les anciens écarts numériques entre longueurs ne sont pas résolus par cette série.

Résultat exploratoire lié à Gemma 4 E4B Q4K et à ce prompt. Le contraste natif déclenche un changement de symbole, mais le candidat suivi substitue aussi l'entité. Cela motive un prochain essai excluant le token d'entité et testant des positions ultérieures plus larges, avec un contrôle explicite du nom ; cette piste n'est pas lancée. L'échec du seul token 17 n'exclut pas ces groupes non testés.

Code de lancement eab503f4 ; binaire d5138ff5f3e889eeb7c00356370468fc6747d192ba044d3ff1bfc14c7646b61c. Traces : /home/pat/Projects/larql-research/exploratory-natural-fact-edit/target-context-probe-20261021. Poids et vindex inchangés, aucune publication.
