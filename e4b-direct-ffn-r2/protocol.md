# E4B · Révision R2 avec attention préparée · 28 décembre 2026

**Hypothèse.** La déquantification répétée des matrices Q/K/V/O reste un coût important dans la révision moteur R1. Préparer ces tenseurs une seule fois doit abaisser la médiane de décodage sous 2 s et accélérer les appels sans aucun changement numérique par rapport à R1. Cette étude mesure un coût d’exécution sur des entrées déjà connues. Aucune hypothèse factuelle supplémentaire.

## Principe et risques

- Conserver le FFN quantifié direct de R1, les chemins d’attention f32 du modèle, l’ordre des opérations et les mêmes noyaux. L’API explicite PreparedQuantFfnDecode lie les matrices à la référence du modèle et de l’index. Ne conserver dans cet objet aucun historique de séquence ni état utilisateur. Garder les caches KV par séquence.
- Vérifier les dimensions, formats et longueurs des 42 couches avant allocation. Les 168 matrices matérialisées représentent 2 569 011 200 octets de f32. Ce plafond ne comprend ni les métadonnées ni les temporaires. Contrôler le plafond du service entier, le swap, le temps initial et le coût par appel. Distinguer coût de préparation, première lecture à froid et décodage stabilisé. Le temps de préparation doit être inclus dans le coût amorti.
- Seuils fixés avant mesure. Médiane ≤2 s avec tête de sortie et médiane inférieure à R1. Montrer aussi p95, coût moyen avec préparation et médiane des traces hors trois références supplémentaires propres à R1. En cas de coût de préparation excessif, décrire la pénalité pour une séquence courte. Ne pas traiter des services successifs comme un banc aléatoire sous charge constante.

## Budget et falsification

Une fois R1 terminée et vérifiée, reprendre ses 26 parents et son plan. Zéro préfill, 170 pas principaux puis suites intercalées jusqu’à 64 pas libres, 234 appels et 234 positions maximum. Un seul service CPU, verrou partagé et limites haute/maximale/swap de 22/24/8 Gio, limite de 1 800 s arrêt compris. Vérifier les 17 fichiers du modèle et les deux archives avant et après. Arrêt sans relance à la première différence binaire de logits ou de cache avec R1, à la première erreur de provenance ou au dépassement de ressources. Aucun étalonnage ni sélection de prompts.

Recalculer hors modèle les contrôles mécanistes, les 20 verdicts complets de v2, les écarts sur tous les logits et l’identité des sorties et des caches avec R1, suites comprises. Une égalité bit à bit avec R1 ne constituerait pas une égalité avec le moteur historique. Aucune modification du répartiteur par défaut. Clôturer les variantes de cette optimisation après ce test.

**Disponibilité avant départ.** Cette variante réserve davantage de mémoire physique. Le seuil préalable propre à R2 est de 24 Gio de RAM disponible, 7 Gio de swap libre et au moins 32 Gio disponibles au total, vérifiés deux fois en l’absence de tâche lourde. Le seuil hérité de v1 et utilisé en R1 était de 20 et 8 Gio respectivement. Le changement est décidé avant le gel de R2, l’hôte ayant près de 26 Gio disponibles en RAM et 7,7 Gio libres en swap. Les limites systemd de 22/24/8 Gio sont inchangées.
