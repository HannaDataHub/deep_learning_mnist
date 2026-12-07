# Qui lance quoi : étapes 5 et 6

> Tableau de répartition des runs. Préparé par P4. Les colonnes **« À remplir »** se complètent une fois la durée d'un run mesurée (`s_per_step` dans le JSON ou la ligne de bilan du run).

## 0. Avant de lancer quoi que ce soit (tout le monde)
- [ ] `git checkout main && git pull` puis `git describe --tags` : on doit être **au tag `config-frozen` ou après**. Personne ne modifie `configs/uda_default.yaml`.
- [ ] `python -m pytest -q` passe.
- [ ] Les commandes se lancent **depuis la racine du repo**, avec le venv activé.
- [ ] Les scripts `scripts/*.sh` sont en **bash** (Git Bash, WSL, Colab). Sous **PowerShell**, utiliser les boucles de ce document.
- [ ] Machine utilisée notée dans la colonne « Machine » (PC perso CPU / Colab GPU…) : les durées ne sont **pas comparables** d'une machine à l'autre.

## 1. Budget de calcul (à remplir)
Mesure sur la machine qui fera les vrais runs : `steps=400` puis lire `s_per_step`.

| Donnée | Valeur |
|---|---|
| `s_per_step` UDA mesuré (machine : ______) | **À remplir** |
| Durée d'un run UDA complet = `s_per_step` × 5000 | **À remplir** |
| Durée d'un run baseline = `s_per_step` × 3000 | **À remplir** |
| Heure limite d'envoi des JSON (étape 6) | **À remplir** |

**Règle de calcul :** durée par personne = nombre de runs × durée d'un run UDA.

## 2. Étape 5 : expériences principales
Les baselines (P1) sont terminées à l'étape 1. Ici, un seul chantier de calcul : UDA complet.

| # | Qui | Quoi | Seeds | Nb runs | Dossier de sortie | Machine | Durée totale |
|---|---|---|---|---|---|---|---|
| 5.1 | **P3** | UDA complet (`uda_default.yaml`) | 0, 1, 2, 3, 4 | 5 | `results/uda/` | À remplir | À remplir |

**Commande (PowerShell) :**
```powershell
foreach ($s in 0..4) { python -m src.train_uda --config configs/uda_default.yaml --seed $s }
```
**Plan de secours :** si P3 a terminé moins de 3 seeds à mi-étape, P4 lance les seeds 3 et 4 (`foreach ($s in 3..4) {...}`) sur sa machine ou sur Colab. Prévenir P3 pour qu'il ne les relance pas.

**Sans calcul, en parallèle :**

| Qui | Livrable | Source |
|---|---|---|
| P1 | Matrices de confusion, exemples mal classés | `final["confusion"]` déjà stockée dans chaque JSON (le notebook trace la matrice) |
| P2 | Figure « augmentations qui changent le label » | `augmentations.py` |
| P4 | Tableau principal, courbes, boîte à moustaches | notebook d'analyse |

## 3. Étape 6 : ablations
Toutes en **3 seeds (0, 1, 2)**. Pour gagner des runs, **les configurations identiques à UDA complet ne sont pas relancées** : `ra_ops=default`, `tsa=exp` et `n_unlabeled=59 900` (tout le reste) sont déjà dans `results/uda/` (seeds 0-2). Au moment du tracé, filtrer sur les seeds 0-2 pour comparer à armes égales.

| # | Priorité | Qui | Ablation | Variantes | Seeds | Nb runs | Dossier de sortie | Machine | Durée totale |
|---|---|---|---|---|---|---|---|---|---|
| 6.1 | SHOULD | **P1** | Composants | `no_masking`, `no_sharpening`, `no_tsa` | 0-2 | 9 | `results/ablations/<variante>/` | À remplir | À remplir |
| 6.2 | SHOULD | **P2** | Bruit simple vs RandAugment | `gaussian_noise` | 0-2 | 3 | `results/ablations/gaussian_noise/` | À remplir | À remplir |
| 6.3 | COULD | **P2** | Jeu d'opérations RandAugment | `simple`, `rich` (`default` réutilisé) | 0-2 | 6 | `results/ablations/ra_simple/`, `ra_rich/` | À remplir | À remplir |
| 6.4 | COULD | **P3** | Schedules TSA | `log`, `linear` (`exp` réutilisé) | 0-2 | 6 | `results/ablations/tsa_log/`, `tsa_linear/` | À remplir | À remplir |
| 6.5 | COULD | **P4** | Quantité de non-labellisé | 20 000, 10 000, 5 000 (59 900 réutilisé) | 0-2 | 9 | `results/ablations/unlab_<n>/` | À remplir | À remplir |
| 6.6 | COULD+ | **P4** | Nombre de labels | 50, 200 | 0-2 | 6 | `results/ablations/labels_<n>/` | À remplir | À remplir |
| 6.7 | COULD+ | **P3** | Sensibilité λ, β, τ | 1 valeur plus basse et 1 plus haute chacun (à choisir avec P4) | 0-1 | 12 | `results/ablations/sens_...` | À remplir | À remplir |

**Charge par personne (hors COULD+) :** P1 = 9 runs · P2 = 3 (SHOULD) + 6 (COULD) = 9 · P3 = 6 (+ 5 à l'étape 5) · P4 = 9. Total ≈ 33 runs d'ablations.

**Si le temps manque, on coupe dans cet ordre :** 6.7 → 6.6 → 6.5 → 6.4 → 6.3. On garde **toujours** 6.1 et 6.2.

### Commandes (PowerShell)
**6.1 : P1, composants**
```powershell
foreach ($a in "no_masking","no_sharpening","no_tsa") {
  foreach ($s in 0..2) { python -m src.train_uda --config configs/uda_default.yaml --ablation "configs/ablations/$a.yaml" --seed $s }
}
```
**6.2 : P2, bruit gaussien**
```powershell
foreach ($s in 0..2) { python -m src.train_uda --config configs/uda_default.yaml --ablation configs/ablations/gaussian_noise.yaml --seed $s }
```
**6.3 : P2, jeu d'opérations**
```powershell
foreach ($o in "simple","rich") {
  foreach ($s in 0..2) { python -m src.train_uda --config configs/uda_default.yaml --seed $s --set "ra_ops=$o" "out_dir=results/ablations/ra_$o" }
}
```
**6.4 : P3, schedules TSA**
```powershell
foreach ($t in "log","linear") {
  foreach ($s in 0..2) { python -m src.train_uda --config configs/uda_default.yaml --seed $s --set "tsa=$t" "out_dir=results/ablations/tsa_$t" }
}
```
**6.5 : P4, quantité de non-labellisé**
```powershell
foreach ($n in 20000,10000,5000) {
  foreach ($s in 0..2) { python -m src.train_uda --config configs/uda_default.yaml --seed $s --set "n_unlabeled=$n" "out_dir=results/ablations/unlab_$n" }
}
```
**6.6 : P4, 50 et 200 labels** (la baseline à 50 / 200 labels n'existe pas encore : la lancer aussi si on veut une vraie comparaison)
```powershell
foreach ($n in 50,200) {
  foreach ($s in 0..2) { python -m src.train_uda --config configs/uda_default.yaml --seed $s --set "n_labeled=$n" "out_dir=results/ablations/labels_$n" }
}
```
**6.7 : P3, sensibilité** (exemple pour β ; adapter pour `lambda_u` et `tau`)
```powershell
foreach ($b in 0.6,0.95) {
  foreach ($s in 0..1) { python -m src.train_uda --config configs/uda_default.yaml --seed $s --set "beta=$b" "out_dir=results/ablations/sens_beta_$b" }
}
```

### Équivalent bash (Colab, Git Bash, WSL)
```bash
for s in 0 1 2; do python -m src.train_uda --config configs/uda_default.yaml --seed $s --set tsa=log out_dir=results/ablations/tsa_log; done
```
(même schéma pour les autres : seul le format des boucles change).

## 4. Règles pour rendre les résultats
1. **Un run terminé = un JSON** `results/.../<nom>_seed<k>.json`. Vérifier qu'il existe et que `final.error` est plausible avant de passer au suivant.
2. **Pousser les JSON via une PR** nommée `results: <ablation>`. Un dossier par ablation, donc pas de conflit de fusion.
3. **Ne rien relancer après l'heure limite** (voir §1). P4 agrège, pose le tag `v1.0-final-runs` et annonce « code gelé ».
4. **Run raté ou interrompu** : le relancer avec la même seed, ne pas modifier la config, prévenir P4 s'il manque des seeds. Une ablation incomplète est rapportée telle quelle (moins de seeds), en le signalant dans le tableau.
5. **Pas de réglage sur le test set** : on ne change aucun hyperparamètre en regardant l'erreur de test des ablations.

## 5. Suivi (P4 met à jour)
Légende : ⬜ pas lancé · 🟨 en cours · ✅ terminé et poussé · 🟥 problème

| # | Qui | Seeds terminées | Poussé (PR) | Statut | Remarque |
|---|---|---|---|---|---|
| 5.1 | P3 | _ / 5 | ☐ | ⬜ | |
| 6.1 | P1 | _ / 9 | ☐ | ⬜ | |
| 6.2 | P2 | _ / 3 | ☐ | ⬜ | |
| 6.3 | P2 | _ / 6 | ☐ | ⬜ | |
| 6.4 | P3 | _ / 6 | ☐ | ⬜ | |
| 6.5 | P4 | _ / 9 | ☐ | ⬜ | |
| 6.6 | P4 | _ / 6 | ☐ | ⬜ | |
| 6.7 | P3 | _ / 12 | ☐ | ⬜ | |
