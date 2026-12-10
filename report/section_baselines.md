# 3. Baseline : réseau entraîné sur 100 exemples

## 3.1 Protocole

MNIST contient 60 000 images d'entraînement et 10 000 images de test réparties en dix chiffres [9]. Pour les expériences à faible quantité de labels, nous sélectionnons 100 images d'entraînement, soit 10 par chiffre. Le tirage dépend de la seed. Le jeu test ne sert pas au réglage des paramètres ; pour comparer les méthodes, nous retenons l'erreur mesurée au dernier step d'entraînement.

Toutes les expériences utilisent la même architecture `SmallCNN` et les mêmes paramètres d'entraînement : batch de 64 images, SGD avec taux d'apprentissage initial de 0,03, momentum de 0,9, Nesterov et weight decay de 5 × 10⁻⁴. Le taux d'apprentissage suit une décroissance cosinus pendant 3 000 steps. Nous comparons trois traitements des images : aucune augmentation, une augmentation faible par translation et RandAugment adapté à MNIST. Chaque baseline est entraînée avec cinq seeds (0 à 4) afin de mesurer la variabilité liée au tirage et à l'entraînement.

Comme repère, nous entraînons également le même modèle sur les 60 000 images d'entraînement avec leurs labels, sans augmentation. Cette borne haute n'est exécutée qu'avec la seed 0 ; elle n'est donc pas incluse dans les moyennes sur cinq seeds.

## 3.2 Résultats

| Configuration | Images étiquetées | Augmentation | Erreur test finale, moyenne ± écart-type | Nombre de seeds |
|---|---:|---|---:|---:|
| Baseline 1 | 100 | Aucune | 30,87 ± 2,77 % | 5 |
| Baseline 2 | 100 | Faible, translation | 15,14 ± 1,97 % | 5 |
| Baseline 3 | 100 | RandAugment (default actuel) | 10,85 ± 1,14 % | 5 |
| Borne haute | 60 000 | Aucune | 1,44 % | 1 |

**Tableau 2 — Erreur de classification sur le test MNIST.** La moyenne et l'écart-type sont calculés sur les cinq seeds pour les baselines à 100 labels. La borne haute correspond à un seul entraînement.

Les augmentations améliorent la baseline sans augmentation : l'erreur passe de 30,87 % à 15,14 % avec la translation, puis à 10,85 % avec RandAugment default. La borne haute obtient 1,44 % avec les 60 000 images d'entraînement annotées ; elle sert de repère et n'est pas directement comparable aux expériences à 100 labels. Les runs 10,85 ± 1,14 % proviennent des cinq seeds du jeu default actuel (`results/aug_sets/default/`). L'ancien résultat 11,71 ± 1,41 % correspond à l'ancien jeu d'opérations et n'est pas utilisé ici.

La Figure 3 montre l'évolution de l'erreur test pendant l'entraînement, avec la moyenne et l'écart-type entre seeds. La Figure 4 compare les erreurs finales.

## 3.3 Analyse

Les trois résultats montrent que l'augmentation des images aide le modèle lorsqu'il ne dispose que de 100 labels. Dans le mini-test des jeux RandAugment, les erreurs moyennes sont de 9,38 ± 1,27 % pour `simple`, 10,85 ± 1,14 % pour `default` et 9,25 ± 2,02 % pour `rich` (cinq seeds chacun). `rich` obtient la plus faible moyenne, mais la variabilité entre seeds incite à ne pas surinterpréter ce faible écart.

![Figure 3 — Évolution de l'erreur test des baselines](../results/figures/baseline_learning_curves.png)

![Figure 4 — Comparaison des erreurs finales](../results/figures/baseline_final_comparison.png)

Ces résultats établissent la référence supervisée pour la suite du projet. Ils ne permettent pas encore de conclure sur l'apport d'UDA : cette méthode semi-supervisée doit être comparée à ces baselines dans les mêmes conditions.

Les résultats détaillés sont enregistrés dans `results/baseline/` et `results/upper_bound/`. Les figures correspondantes sont `results/figures/baseline_learning_curves.png` et `results/figures/baseline_final_comparison.png`.
