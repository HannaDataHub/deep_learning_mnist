## 2.3 Augmentations de données

### RandAugment dans l'article

Xie et al. (2020) utilisent RandAugment pour produire la version bruitée des exemples non labellisés dans le consistency training. RandAugment ne cherche pas de politique d'augmentation : à chaque image, il applique 2 opérations tirées uniformément dans une liste de 15 transformations, chacune avec une magnitude tirée dans [1, 10[ et une probabilité de 0,5 (Annexe A.2 de l'article). Les auteurs observent que plus la liste est variée, meilleurs sont les résultats (Fig. 5).

### Adaptation à MNIST

Nous reprenons ce principe en 14 opérations implémentées dans `src/augmentations.py` : la 15e, Color, est retirée d'office, car MNIST est en niveaux de gris. Nous avons ensuite inspecté chaque opération sur des chiffres (6, 9, 1, 7) à trois magnitudes (2, 5, 9), voir `report/figures/grille_par_operation.png`. Le choix des opérations et des amplitudes repose uniquement sur ces images, jamais sur l'erreur test.

| Opération | Gardée ? | Amplitude max | Raison observée |
|---|---|---|---|
| Rotate | oui | ±20° (30° au départ) | à 30°, les 1 et 7 déjà inclinés deviennent presque horizontaux |
| Shear X / Y | oui | ±0,3 | lisible à toutes les magnitudes |
| Translate X / Y | oui | 20 % de l'image (30 % au départ) | à 30 %, le chiffre sortait du cadre (6, 9 et 7 coupés) |
| Cutout | oui | 25 % de l'image (40 % au départ) | à 40 %, le 1 était réduit à un tronçon |
| Brightness / Contrast | oui | facteur 1 ± 0,5 (1 ± 0,9 au départ) | facteur minimal 0,19 : trait quasi invisible |
| Sharpness / Autocontrast | oui | inchangé | lisible |
| Equalize / Posterize | `rich` seulement | inchangé | trait épaissi ou effet faible, mais lisible |
| Solarize | non | retirée | ne laisse que des contours fins à toutes les magnitudes |
| Invert | non | retirée | donne du noir sur blanc alors que tout MNIST est blanc sur noir |
| Color | non | sans objet | images en niveaux de gris |

Solarize et Invert restent dans `ALL_OPS` pour l'inspection et la documentation, mais sont absentes des trois jeux utilisés à l'entraînement :

- **simple** : rotate, translate_x, translate_y ;
- **default** (utilisé pour UDA) : simple + shear_x, shear_y, sharpness, contrast, brightness, autocontrast, cutout ;
- **rich** : default + equalize, posterize.

### Diversité vs validité

Plus une augmentation est variée, plus elle aide le modèle, mais une transformation trop forte rend le chiffre illisible ou change sa classe. Les grilles `grille_default.png` et `grille_rich.png`, générées après réduction des amplitudes, ne montrent aucun chiffre détruit : par exemple [décrire un exemple valide, ex. un 7 sombre mais lisible dans `grille_default.png`].

Le risque n'est pas nul. Dans `grille_par_operation.png`, cutout à magnitude 9 efface la boucle d'un 9, qui ressemble alors à un 4. Nous gardons ce risque, car il est rare (le carré est placé au hasard et tombe le plus souvent sur le fond) et fait partie de la diversité recherchée. De même, `simple` peut sortir un chiffre presque entièrement du cadre quand rotation et translation s'ajoutent (grille `grille_simple.png`).

### Bruit gaussien

Le bruit gaussien (`AddGaussianNoise`, écart-type [valeur du fichier de config]) représente le « bruit simple » des méthodes antérieures. Sa comparaison avec RandAugment est faite à l'étape 6.

### Mini-test supervisé

Pour illustrer l'effet des jeux, nous avons entraîné le modèle de base (100 labels, 3 000 steps, seeds 0 à 4) avec chacun des trois jeux RandAugment (`results/aug_sets/`, agrégation dans `results/summary.csv`).

| Jeu | Erreur test (moyenne ± écart-type, n = 5) |
|---|---|
| simple | 9,38 ± 1,27 % |
| default | 10,85 ± 1,14 % |
| rich | 9,25 ± 2,02 % |

Les écarts entre les trois jeux sont du même ordre que les écarts-types : ce test ne permet pas de les départager. Il illustre seulement, comme la Table 1 de l'article, que les trois jeux restent bien meilleurs que l'entraînement sans augmentation (30,87 ± 2,77 %) ou avec augmentation faible (15,14 ± 1,97 %). Le choix des jeux repose sur l'inspection visuelle, pas sur ces erreurs.

### Références

- Xie, Q., Dai, Z., Hovy, E., Luong, M.-T., Le, Q. V. (2020). *Unsupervised Data Augmentation for Consistency Training*. arXiv:1904.12848.
- Cubuk, E. D., Zoph, B., Shlens, J., Le, Q. V. (2020). *RandAugment: Practical automated data augmentation with a reduced search space*. CVPR Workshops.