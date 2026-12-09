# Suivi du projet MNIST

Ce document garde une trace des décisions, des actions réalisées, de leur raison et de l'étape du planning correspondante. Il est à compléter au fil du projet.

## Objectif et livrables

Étudier la classification de chiffres MNIST avec seulement 100 exemples étiquetés (10 par classe), et comparer une approche semi-supervisée UDA à des baselines supervisées.

Livrables prévus : description des méthodes, baseline à 100 labels, résultats, références, code commenté en annexe et rapport d'environ dix pages. L'équipe a retenu la piste semi-supervisée UDA pour ce dépôt.

## Protocole retenu par l'équipe

- 100 exemples étiquetés, équilibrés à 10 par classe.
- Le split dépend de la seed ; les autres exemples d'entraînement sont non étiquetés pour UDA.
- Baselines : sans augmentation (`none`), augmentation faible (`weak`) et RandAugment (`randaugment`).
- 5 seeds pour les baselines et UDA ; 3 pour les ablations ; 1 pour la borne haute entraînée sur les 60 000 exemples étiquetés.
- Même modèle `SmallCNN` pour comparer les méthodes.
- Le jeu de test sert à l'évaluation finale, pas au choix des hyperparamètres.

Les valeurs détaillées sont dans `configs/baseline.yaml`, `configs/uda_default.yaml` et `configs/ablations/`. Les configurations du dépôt fournissent les paramètres d'exécution ; les décisions de protocole ci-dessus ont été confirmées par l'équipe.

## Journal des actions

| Date | Étape | Action et raison | Résultat |
|---|---|---|---|
| 2026-12-04 | Mise en place | Dépôt GitHub cloné dans le dossier du projet. | Dépôt local prêt. |
| 2026-12-04 | Mise en place Git | Branche personnelle `mariam` créée et publiée sur GitHub pour travailler sans pousser directement sur la branche principale. | `mariam` suit `origin/mariam`. La branche principale distante est `master`. |
| 2026-12-04 | Cadrage | Lecture du README, du planning et des fichiers de `src/`. | Le code fournit déjà les briques MNIST, baselines et UDA ; les expériences et résultats restent à réaliser. |
| 2026-12-06 | Cadrage, étape 0 | Protocole commun confirmé par l'équipe : labels, seeds, baselines, modèle commun et borne haute. | Base commune pour les expériences. |
| 2026-12-09 | Étape 0, tâches P1 | Vérification de l'environnement avant les tests. Python 3.10.11 est disponible ; `.venv` a été créé. | Les dépendances du projet ne sont pas installées. |
| 2026-12-09 | Étape 0, tâches P1 | Installation de `requirements.txt` tentée pour pouvoir lancer `pytest` et les vérifications dynamiques. | Échec d'accès DNS à l'index de paquets, y compris lors de la tentative avec accès réseau. `pytest` n'a pas été exécuté et MNIST n'est pas téléchargé. |
| 2026-12-09 | Étape 0, tâches P1 | Inspection de `src/data.py` et `src/models.py` en attendant les dépendances. | Le code prévoit 10 labels par classe avec seed et 10 sorties du modèle. Environ 56 714 paramètres entraînables selon l'architecture. Ces points restent à confirmer par exécution. |
| 2026-12-09 | Reprise de l'étape 0, tâches P1 | Nouvel état de `.venv`, de `data/` et de la branche vérifié ; inspection statique ciblée du split et de l'architecture. | `.venv` ne contient toujours que pip/setuptools et `data/` est absent. Le code calcule 10 labels par classe pour la config à 100 labels et prend le complément pour le split non étiqueté. Aucun test ou passage avant du modèle n'est possible sans les dépendances. Seul `docs/SUIVI_PROJET.md` est un fichier suivi non encore ajouté à Git. |
| 2026-12-09 | Étape 0, tâches P1 | Après installation des dépendances par l'utilisateur dans `.venv`, vérification des imports et lancement de `pytest -q`. | Imports OK (`torch 2.14.1+cpu`, `torchvision 0.29.2+cpu`, `numpy 2.2.6`, `pytest 9.2.0`) ; 5 tests passent. |
| 2026-12-09 | Étape 0, tâches P1 | Téléchargement de MNIST par `load_mnist()` pour valider l'accès aux données et les tailles. | Téléchargement réussi ; 60 000 exemples d'entraînement et 10 000 exemples de test, 10 classes. Les données restent sous `data/`, ignoré par Git. |
| 2026-12-09 | Étape 0, tâches P1 | Vérification dynamique du split réel avec seed 0 et passage d'un batch factice dans `SmallCNN`. | 100 indices étiquetés, 59 900 non étiquetés, exactement 10 par classe, aucun chevauchement, split reproductible ; sortie `(4, 10)` ; 56 714 paramètres entraînables. Vérifications réussies. |

## État actuel et prochaines actions

**Étape courante : étape 0 — cadrage et mise en place.** Les vérifications P1 sont terminées : environnement, tests, téléchargement MNIST, split et modèle sont validés. Les autres tâches attribuées à P2, P3 et P4 restent à confirmer par leurs responsables.

1. Communiquer les résultats P1 à l'équipe.
2. Vérifier que les tâches communes restantes de l'étape 0 sont terminées.
3. Passer à l'étape 1 : baselines et borne haute selon le protocole fixé.

## Repères Git pour le travail d'équipe

- Travailler sur `mariam`, committer et pousser les changements sur cette branche.
- Proposer l'intégration par pull request vers `master`, avec relecture d'un autre membre.
- Ne pas pousser directement sur `master`.
- Avant de committer, vérifier `git status` et ne sélectionner que les fichiers utiles. Les données MNIST et `.venv` ne doivent pas être versionnées.

## Étapes suivantes du planning

| Étape | Objectif principal |
|---|---|
| 1 — Données et baselines | Valider le pipeline P1, lancer les baselines et la borne haute, produire le tableau de comparaison. |
| 2 — Augmentations | Vérifier visuellement les augmentations et figer RandAugment adapté à MNIST. |
| 3 — Implémentation UDA | Obtenir un entraînement UDA complet et vérifier ses pertes et métriques. |
| 4 — Intégration et réglage | Comparer UDA à la baseline selon le protocole de validation retenu, puis figer la configuration. |
| 5 — Expériences principales | Lancer les seeds prévus et produire les résultats comparatifs. |
| 6 — Ablations | Mesurer l'effet des composants et variantes retenus. |
| 7 — Rapport et finalisation | Vérifier les chiffres, commenter le code et finaliser le rapport et ses annexes. |

