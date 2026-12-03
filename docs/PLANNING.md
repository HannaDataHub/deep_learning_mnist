# Planning : projet MNIST 100 labels (UDA), par étape et par personne

Rôles : **P1** Données & baselines · **P2** Augmentations · **P3** Cœur UDA · **P4** Expériences, analyse, rapport, coordination.
Durées indicatives pour tenir en **1 semaine** (les étapes 1 à 3 se font en parallèle).

## Règles pour aller vite
1. Interface du code figée dès l'étape 0 (squelette fourni) : personne ne bloque personne.
2. Un Pull Request par livrable, relu en 10 min par une autre personne, mergé le jour même.
3. Chacun rédige la section du rapport qui correspond à son code, dès que son étape est finie.
4. Le **test set ne sert jamais à régler un hyperparamètre**. On rapporte l'erreur au dernier step, en moyenne ± écart-type sur plusieurs seeds.
5. Point de 10 min par jour : fait / prévu / bloqué.

## Vue d'ensemble

| Étape | Contenu | Durée indicative | En parallèle de |
|---|---|---|---|
| 0 | Cadrage et mise en place | ½ j | — |
| 1 | Données et baselines | 1 j | 2, 3 |
| 2 | Augmentations | 1 j | 1, 3 |
| 3 | Implémentation d'UDA | 1,5 j | 1, 2 |
| 4 | Intégration et réglage (**GO / NO-GO**) | ½ j | — |
| 5 | Expériences principales | 1 j | — |
| 6 | Ablations | 1 j | début de 7 |
| 7 | Rapport et finalisation | 1,5 j (dont rédaction au fil de l'eau) | — |

---

## Étape 0 — Cadrage et mise en place
**Objectif :** tout le monde peut lancer le code et sait ce qu'il doit livrer.

| Personne | Tâches |
|---|---|
| **Tous** | Lire l'article (chacun la partie liée à son rôle). Figer ensemble, en 45 min max : 100 labels = 10 par classe tirés avec la seed ; nombre de seeds (5 pour baselines et UDA, 3 pour les ablations) ; méthode de réglage des hyperparamètres sans test set ; architecture commune ; périmètre des ablations ; langue et longueur du rapport. Cloner le repo, créer le venv, lancer `pytest -q` |
| **P1** | Vérifier que le téléchargement MNIST et le split 100 / 59 900 fonctionnent |
| **P2** | Générer une première grille d'images augmentées |
| **P3** | Relire `uda.py` contre l'Éq. 1 et la Section 2.4 de l'article |
| **P4** | Créer le repo GitHub, protéger `main`, inviter l'équipe, ouvrir un board (une issue par tâche de ce planning). Créer le Word partagé à partir du squelette. Réserver le calcul (Colab / GPU). Envoyer un mail au prof pour les points ouverts (bibliothèque d'augmentation autorisée ? limite de pages ? code à joindre en fichier ?) |

**Livrables :** repo en ligne, tests verts, Word partagé, décisions notées dans `docs/paper_notes.md`.
**Fini quand :** les 4 personnes ont lancé `pytest` avec succès.

---

## Étape 1 — Données et baselines
**Objectif :** un chiffre fiable pour « réseau sur 100 exemples ».

| Personne | Tâches |
|---|---|
| **P1** (responsable) | Valider `data.py` et `models.py` (nombre de paramètres, forward). Baseline 1 : sans augmentation. Baseline 2 : augmentation faible. Baseline 3 : RandAugment en supervisé (avec le jeu fourni par P2). Commencer par la seed 0, puis 5 seeds. Borne haute : même réseau sur les 60 000 labels. Tableau des baselines |
| **P2** | Fournir à P1 le jeu d'augmentations pour la baseline 3 (voir étape 2) |
| **P3** | Réutiliser `data.py` pour ses tests d'intégration |
| **P4** | Compléter `aggregate.py` sur de vrais résultats |

**Livrables :** `results/baseline/*.json`, tableau des baselines, section 3 du rapport (P1).
**Fini quand :** les 3 baselines et la borne haute ont 5 seeds chacune (1 pour la borne haute).

---

## Étape 2 — Augmentations
**Objectif :** une RandAugment adaptée à MNIST, dont on connaît la validité.

| Personne | Tâches |
|---|---|
| **P2** (responsable) | Visualiser chaque opération (grille type Fig. 2 de l'article). Repérer celles qui rendent le chiffre illisible ou changent de classe (rotation forte, cutout trop grand, invert). Ajuster les amplitudes. Définir les 3 jeux d'opérations simple / default / rich. Mini-test supervisé avec chaque jeu pour vérifier la corrélation « efficace en supervisé = efficace en semi-supervisé » (Table 1 de l'article). Figer le jeu utilisé pour UDA |
| **P1** | Relire `augmentations.py` (relecture croisée) |
| **P3** | Utiliser une augmentation « bidon » (translation) pour tester sa boucle UDA en attendant |
| **P4** | Préparer les figures du rapport à partir de la grille |

**Livrables :** `augmentations.py` finalisé, notebook de visualisation, tableau des opérations retenues / exclues avec justification, section 2.3 du rapport (P2).
**Fini quand :** le jeu `default` est figé et la grille d'exemples est dans `report/figures/`.

---

## Étape 3 — Implémentation d'UDA
**Objectif :** un entraînement UDA qui tourne de bout en bout sans erreur.

| Personne | Tâches |
|---|---|
| **P3** (responsable) | Faire tourner `train_uda.py` (perte supervisée avec TSA, perte de consistance avec stop-gradient, masking, sharpening, cosinus, EMA optionnel). Vérifier : loss qui baisse, taux d'exemples non masqués > 0, pas de NaN. Tester la variante « un seul forward concaténé » si BatchNorm pose problème. Ajouter des tests unitaires |
| **P1** | Relire `uda.py` et `train_uda.py` (relecture croisée) |
| **P2** | Brancher le jeu d'augmentations définitif dans `get_uda_loaders` |
| **P4** | Écrire les sections introduction et 2.1 du rapport. Chronométrer le premier run pour recalibrer le budget de calcul |

**Livrables :** `uda.py`, `train_uda.py` fonctionnels, un run complet de bout en bout, sections 2.2, 2.4 et 2.5 du rapport (P3).
**Fini quand :** un run UDA complet (seed 0) se termine et produit un JSON.

---

## Étape 4 — Intégration et réglage (GO / NO-GO)
**Objectif :** UDA bat la baseline 100 labels, avec une config figée.

| Personne | Tâches |
|---|---|
| **P3** (responsable) | Réglage léger de τ, β, λ et du nombre de steps, avec le protocole fixé à l'étape 0 (jamais sur le test). Figer `uda_default.yaml` |
| **P1** | Comparer sur la seed 0 UDA vs meilleure baseline. Aider au diagnostic si UDA ne gagne pas |
| **P2** | Vérifier que l'augmentation n'est pas trop forte (test avec le jeu `simple` si UDA est instable) |
| **P4** | Répartir les runs des étapes 5 et 6 entre les 4 machines. Rédiger la section 2.6 avec P1 |

**Décision en équipe (15 min) :** UDA < baseline ? Si oui, on continue. Sinon, voir le Plan B.
**Fini quand :** `uda_default.yaml` est figé et la décision GO est prise.

---

## Étape 5 — Expériences principales
**Objectif :** le tableau principal du rapport.

| Personne | Tâches |
|---|---|
| **P3** | UDA complet sur 5 seeds (`run_uda.sh`). Courbes d'apprentissage : loss, taux de masking, erreur test |
| **P1** | Matrices de confusion UDA vs meilleure baseline. Exemples mal classés |
| **P2** | Figure des exemples d'augmentations qui ont changé le label (illustration validité / diversité) |
| **P4** | Agréger (`aggregate.py`), produire le tableau principal baselines vs UDA avec moyenne ± écart-type, tracer les courbes |

**Livrables :** `results/uda/*.json`, tableau principal, courbes, matrices de confusion.
**Fini quand :** le Tableau 3 du rapport (baseline vs UDA vs borne haute) est rempli.

---

## Étape 6 — Ablations
**Objectif :** montrer ce qui fait fonctionner UDA (inspiré des Tables 1, 6 et de la Fig. 5 de l'article). Se fait en dehors des priorités si le temps manque (voir « Priorités »).

| Personne | Ablation | Config |
|---|---|---|
| **P1** | Composants : sans masking, sans sharpening, sans TSA | `configs/ablations/no_*.yaml` |
| **P2** | Augmentation : UDA avec bruit gaussien à la place de RandAugment ; jeux d'opérations simple / default / rich | `gaussian_noise.yaml`, `--set ra_ops=...` |
| **P3** | Schedules TSA (log / linear / exp) ; sensibilité à λ, β, τ | `--set tsa=...` |
| **P4** | Quantité de données non labellisées (59 900 / 20 000 / 10 000 / 5 000) ; agrégation de toutes les ablations ; éventuellement 50 et 200 labels | `--set n_unlabeled=...` |

**Livrables :** `results/ablations/*`, un tableau ou une figure par ablation.
**Fini quand :** plus aucun nouveau run. **Le code est alors gelé** et un tag git `v1.0-final-runs` est posé : les chiffres du rapport correspondent à ce tag.

---

## Étape 7 — Rapport et finalisation
**Objectif :** rapport Word complet, code commenté en annexe, envoi.

| Personne | Tâches |
|---|---|
| **P1** | Finir sections 2.6 et 3 (baseline). Nettoyer et commenter `data.py`, `models.py`, `evaluate.py`, `train_baseline.py`. Relire le code de P3. Vérifier que le README permet de reproduire (clone propre + `pytest`) |
| **P2** | Finir section 2.3 et la partie validité vs diversité de la discussion. Commenter `augmentations.py`. Relire le code de P4 |
| **P3** | Finir sections 2.2, 2.4, 2.5. Commenter `uda.py`, `train_uda.py`. Relire le code de P1 |
| **P4** | Sections 4 (résultats), 5 (discussion, avec les apports de chacun), 6 (conclusion), résumé, références. Insérer le code en annexe. Mise en page finale (titres, légendes, numérotation, table des matières) |
| **Tous** | Relecture croisée du rapport : chacun relit une section qui n'est pas la sienne (cohérence chiffres ↔ tableaux, légendes, fautes). Vérifier chaque chiffre contre `summary.csv`. Supprimer toutes les consignes grisées et les « … ». Envoi à l'adresse du prof indiquée dans la consigne, copie à l'équipe |

**Livrables :** `Rapport.docx` final, annexe code, lien GitHub.
**Fini quand :** la checklist ci-dessous est entièrement cochée.

---

## Budget de calcul (à recalibrer avec le premier run chronométré)
| Famille de runs | Nb de runs | Durée estimée par run* |
|---|---|---|
| Baselines (3 variantes × 5 seeds) + borne haute | 16 | ~1-2 min |
| UDA complet | 5 | ~5-15 min |
| Ablations (~10 variantes × 3 seeds) | ~30 | ~5-15 min |

\* Estimation **non mesurée** : le code n'a pas pu être exécuté lors de sa rédaction. Goulot probable : l'augmentation PIL côté CPU (`num_workers` dans la config). Si trop lent : réduire `steps`, `batch_size_u` ou le nombre de seeds des ablations.

## Priorités si le temps manque
- **MUST :** baseline 100 labels, UDA complet, 5 seeds, tableau comparatif
- **SHOULD :** UDA vs bruit gaussien, ablations masking / sharpening / TSA
- **COULD :** jeux d'opérations, schedules TSA, quantité de non-labellisé, 50 et 200 labels, Pseudo-Label / Π-Model

## Plan B
| Situation | Action |
|---|---|
| UDA n'améliore pas la baseline (étape 4) | Vérifier dans l'ordre : (1) stop-gradient sur la branche originale ; (2) taux d'exemples non masqués pas à 0 (baisser β à 0,6) ; (3) augmentation trop forte (passer au jeu `simple`) ; (4) BatchNorm (un seul forward concaténé) ; (5) plus de steps. Un résultat négatif bien analysé reste un bon rapport |
| Calcul trop lent | Moins de seeds sur les ablations, moins de steps, GPU Colab |
| Retard | Prioriser les sections demandées : méthodes, baseline, résultats, références, code en annexe. Les ablations passent après |
| Deadline plus courte que prévu | Fusionner les étapes 5 et 6 (ablations MUST/SHOULD seulement), commencer la rédaction dès l'étape 3 |

## Checklist finale
- [ ] Description des méthodes
- [ ] Baseline (réseau sur uniquement 100 exemples)
- [ ] Résultats obtenus (tableaux et figures légendées)
- [ ] Références
- [ ] Code commenté en annexe
- [ ] Chaque chiffre du rapport = un chiffre de `summary.csv`
- [ ] Noms de l'équipe sur la page de titre
- [ ] Mail envoyé, rapport en pièce jointe, copie à l'équipe
