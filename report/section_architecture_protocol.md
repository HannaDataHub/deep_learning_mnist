## 2.6 Architecture et protocole d'entraînement

Toutes les expériences utilisent le même réseau convolutif `SmallCNN`. Les images MNIST, en niveaux de gris et de taille 28 × 28, sont normalisées avec la moyenne 0,1307 et l'écart-type 0,3081. Le réseau applique une convolution 3 × 3 à 32 canaux, puis une convolution 3 × 3 à 64 canaux ; chaque bloc comprend une normalisation par lot et une activation ReLU, et les deux premiers blocs sont suivis d'un max-pooling. Une troisième convolution à 64 canaux est suivie d'un pooling adaptatif, d'un dropout de 0,3 et d'une couche linéaire vers les dix classes. Le modèle compte 56 714 paramètres entraînables et renvoie dix logits par image.

Les baselines supervisées utilisent 100 images annotées, soit 10 par chiffre. Le choix des images dépend de la seed ; cinq seeds (0 à 4) sont utilisées. Chaque run dure 3 000 étapes avec des batches de 64 images. La borne haute utilise les 60 000 images annotées et une seed. UDA utilise les mêmes données : un batch labellisé de 32 images et un batch non labellisé de 224 images à chaque étape, pendant 5 000 étapes.

Dans les deux cas, l'optimisation utilise SGD, un taux d'apprentissage initial de 0,03 avec décroissance cosinus, un momentum de 0,9, Nesterov et un weight decay de 0,0005. Pour UDA, le poids de consistance vaut 1,0, la température de sharpening 0,4 et le seuil de masking 0,8. Le Training Signal Annealing suit le schedule logarithmique et les exemples non labellisés reçoivent RandAugment avec le jeu `default`.

L'erreur est mesurée sur les 10 000 images du jeu de test au dernier step. Ces résultats servent à rapporter les performances ; le jeu de test n'est pas utilisé pour choisir les hyperparamètres.
