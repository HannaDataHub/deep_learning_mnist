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
| Baseline 3 | 100 | RandAugment | 11,71 ± 1,41 % | 5 |
| Borne haute | 60 000 | Aucune | 1,44 % | 1 |

**Tableau 2 — Erreur de classification sur le test MNIST.** La moyenne et l'écart-type sont calculés sur les cinq seeds pour les baselines à 100 labels. La borne haute correspond à un seul entraînement.

Les deux augmentations améliorent la baseline sans augmentation dans ces expériences. L'erreur moyenne passe de 30,87 % à 15,14 % avec l'augmentation faible, puis à 11,71 % avec RandAugment. La borne haute obtient 1,44 % avec toutes les images d'entraînement étiquetées ; elle donne un repère de performance et ne constitue pas une comparaison à quantité de labels égale.

La Figure 3 montre l'évolution de l'erreur test pendant l'entraînement, avec la moyenne et l'écart-type entre seeds. La Figure 4 compare les erreurs finales.

![Figure 3 — Évolution de l'erreur test des baselines](../results/figures/baseline_learning_curves.png)

![Figure 4 — Comparaison des erreurs finales](../results/figures/baseline_final_comparison.png)

Ces résultats établissent la référence supervisée pour la suite du projet. Ils ne permettent pas encore de conclure sur l'apport d'UDA : cette méthode semi-supervisée doit être comparée à ces baselines dans les mêmes conditions.

Les résultats détaillés sont enregistrés dans `results/baseline/` et `results/upper_bound/`. Les figures correspondantes sont `results/figures/baseline_learning_curves.png` et `results/figures/baseline_final_comparison.png`.
