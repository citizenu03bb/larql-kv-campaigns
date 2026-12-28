# V4 · Le pays peut changer sans que toute l’identité suive

**Résultat local et incomplet.** L’échange conjoint I reproduit le profil sémantique du donneur sur les quatre contrôles rivière et aéroport. Un contraste D, construit sans London ni Chicago dans les exemples de référence, change le pays sur les deux formulations dans les deux sens et conserve trois de ces quatre réponses. Il perd la rivière de Chicago. Aucune intervention ne satisfait le critère bilatéral strict.

## Mesure

Le [préenregistrement](protocol.md) et le [plan](plan.json) ont été gelés avant les calculs. Le sujet est le dernier token de « The city of London » ou de « The city of Chicago ». Pour chaque intervention, le même cache de cinq positions précède les cinq questions. Aucune des questions n’est encore inscrite dans le cache. Les premiers tokens de réponse sont choisis librement. Les K et V des quatre positions communes sont identiques au bit près. La substitution de toutes les couches du sujet X est donc exactement le parent opposé. La couche 0 est la première. Seules les sources 12 à 23 sont modifiées et les couches partagées en aval peuvent les lire.

| Intervention précoce | Pays P inversé | Pays T inversé | Rivières conservées | Aéroports conservés | Initiales observées ¹ |
|---|---:|---:|---:|---:|---|
| B, sans modification | 0/2 | 0/2 | 2/2 | 2/2 | L, C |
| X, donneur complet | 2/2 | 2/2 | 0/2 | 0/2 | C, L |
| I, échange K et V | 2/2 | 2/2 | 0/2 | 0/2 | C, L |
| K, clés seules | 0/2 | arrêt | arrêt | arrêt | arrêt |
| V, valeurs seules | 2/2 | 1/2 | 0/2 | 0/2 | C, L |
| D, différence moyenne | 2/2 | 2/2 | 1/2 | 2/2 | L, C |
| W, signe inverse de D | 0/2 | hors plan | hors plan | hors plan | hors plan |

¹ Apostrophe initiale dans les deux références. La règle gelée n’accepte que les espaces avant la lettre. Sonde N inadmissible. Son interprétation visuelle reste descriptive. Les échecs de I, V et D existent indépendamment de cette difficulté. G1 est exposé depuis V3. Les quatre réponses de pays sont des mesures répétées sur deux sujets.

## Ce qui distingue D de I

D ajoute, à la seule ligne du sujet, la moyenne de Boston et Seattle moins celle de Manchester et Edinburgh. Signe positif pour London et négatif pour Chicago, gain 1. Les quatre villes sont encodées sur le même préfixe. L’application ne requiert qu’un vecteur commun et le signe choisi de l’extérieur. Le choix du sens suppose donc de connaître la transition voulue.

| Receveur sous D | Pays P puis T | Avances du 2e token | Rivière | Aéroport |
|---|---|---|---|---|
| London | United States deux fois | 5,365 et 4,526 | Thames +3,127 | Heathrow +0,641 |
| Chicago | United Kingdom deux fois | 9,596 et 9,723 | River Don | O’Hare +0,881 au premier ID |

Les quatre suites après le pays sont un point et un double saut de ligne. L’examen ne couvre que deux tokens supplémentaires. La marge de Heathrow descend de 2,190 à 0,641. L’argmax conservé peut masquer une dégradation importante. Pour Chicago, « River » gagne de 7,324 puis « Don » de 0,415. Cette troisième réponse exclut une simple permutation des réponses observées.

**Diagnostic exploratoire après gel.** Lorsque I et D génèrent exactement le même pays puis un point, on peut comparer au même pas le logit du nom du receveur moins celui de l’autre ville. Sur P puis T, I donne −8,59 et −8,49 pour London, −15,26 et −16,56 pour Chicago. D donne +9,95 et +8,45 pour London, +4,69 et +4,77 pour Chicago. Sous I, Chicago produit effectivement « United Kingdom. London » deux fois, avec de petites marges sur London (0,373 et 0,046). Sous D, aucun nom n'est le premier choix et les rangs du receveur vont de 4 à 15. Ne pas transformer ce diagnostic en réussite de génération. Voir [rangs](names.tsv).

**Factorisation locale.** Sur P, le premier choix libre est toujours United dans B,K,V,I. Le contraste signé entre les deux fins de pays est donc comparable au même historique textuel. Le changement dû à V vaut +26,52 et +25,55 logits, celui dû à K +0,016 et −0,204. L’interaction I−K−V+B vaut −0,227 et +0,187. Ce résultat porte sur le remplacement direct au site choisi. Les clés natives restent nécessaires à l’attention. Il ne démontre ni des clés inutiles ni une valeur isolant le pays. V donne « state of Illinois. » pour London sur T. [Calcul factoriel](factorial.tsv).

**Point tardif.** Sur les quatre trajectoires V3 de pays, R2 reproduit les 12 argmax vérifiés, écart absolu maximal de 0,00003911 logit. Les sondes tardives de rivière et d’aéroport suivent toutes le donneur. Les frontières y diffèrent, les suffixes intacts peuvent garder de l’information. La comparaison précoce reste la plus probante. [Contrôle moteur](replay.tsv).

## Relecture et portée

- 439 décodages R2 sur 521 autorisés, 59 branches, 0 préfill, 82 pas économisés par l’arrêt K. Service unique de 825,14 s, pic 20,4 Gio et 4,5 Gio de swap. Les 17 empreintes du modèle sont inchangées. Aucun poids, vindex ou fichier VLP modifié. Aucun logit corrigé.
- [Trajectoires et marges](answers.tsv), [audit](verified.json), [contrastes descriptifs](contrast.tsv), [gel](freeze.sha256), [reçu](run/receipt.json). Les divergences de Jensen-Shannon en nats comparent les distributions au premier ID où les deux parents divergent, si le préfixe généré est commun. La fraction est la position sur le contraste des deux ID, pas une probabilité. Elle ne détecte pas à elle seule une troisième réponse.
- Le verdict textuel et les seuils sont préenregistrés. L’audit hors ligne et les diagnostics numériques V4 ont été écrits après le gel. L’audit vérifie les historiques, les entrées au niveau des octets, les décisions gloutonnes, les embranchements et les comptes. Il ne recalcule pas les produits matriciels du moteur.
- [Vecteur](direction.f32) de 14 336 float32 little-endian, 57 344 octets, ordre croissant L12–23, K puis V. Utiliser uniquement avec la géométrie, l’index de position 4 et le préfixe documentés. Le script contrôle la géométrie et l’empreinte du vecteur. Le format KV seul ne contient pas l’identité du modèle ni les tokens. Aucun transfert vers un autre préfixe, une autre position ou un autre modèle n’est établi. La construction reste dépendante de quatre exemples. Une direction géographique, lexicale ou stylistique corrélée suffit potentiellement à expliquer les résultats.
- Pas de recalibration sur G1. [V4b](../kv-binding-v4b/protocol.md) étudie séparément une déclaration explicite.

Vérification locale sans inférence depuis ce dossier

```bash
export OPENBLAS_NUM_THREADS=1
py=/home/pat/Projects/pokeprice/.venv/bin/python
bash close.sh
"$py" -B vector.py verify
sha256sum --quiet -c results.sha256
```

L’application seule lit le cache du receveur et le vecteur. Elle ne lance pas le modèle. Exemple sur un chemin de sortie neuf

```bash
"$py" -B vector.py apply US run/BP0.input london-us.input
cmp london-us.input run/DP0.input
```
