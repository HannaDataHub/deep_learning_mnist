"""Entraînement UDA (Eq. 1 de l'article) : perte supervisée (+TSA) + lambda * perte de consistance.
Responsable : P3.
Usage : python -m src.train_uda --config configs/uda_default.yaml --seed 0
        python -m src.train_uda --config configs/uda_default.yaml --ablation configs/ablations/no_tsa.yaml --seed 0

Chronométrage (pour le budget de calcul) : chaque ligne de l'historique contient `train_time_s`
(temps d'entraînement cumulé, évaluations exclues) et `s_per_step`. Le résultat final contient
`setup_time_s`, `train_time_s`, `eval_time_s`, `total_time_s` et `s_per_step`.
"""
import argparse
import time

import numpy as np
import torch

from src.data import get_test_loader, get_uda_loaders, load_mnist, split_labeled_unlabeled
from src.evaluate import evaluate
from src.models import SmallCNN
from src.uda import consistency_loss, cosine_lr, supervised_loss, tsa_threshold
from src.utils import EMA, get_device, merge_configs, save_results, set_seed


def now(device) -> float:
    """Heure courante en secondes. Sur GPU on attend la fin des calculs en cours (asynchrones),
    sinon le chronomètre sous-estimerait le temps réel."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def main():
    # Mesure le temps total écoulé depuis le début du script.
    t_script = time.perf_counter()

    # Définit les paramètres acceptés en ligne de commande.
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/uda_default.yaml")
    ap.add_argument("--ablation", default=None, help="yaml de surcharge (configs/ablations/*.yaml)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="surcharges clé=valeur")
    args = ap.parse_args()

    # Fusionne la configuration principale, la configuration d'ablation éventuelle
    # et les surcharges --set. La seed passée en argument remplace celle du YAML.
    cfg = merge_configs(args.config, args.ablation, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed

    # Initialise Python, NumPy et PyTorch afin d'obtenir des résultats reproductibles.
    set_seed(cfg["seed"])
    device = get_device()

    # --- données ---
    # Charge MNIST puis sépare les indices labellisés et non labellisés.
    train_set, test_set = load_mnist(cfg["data_root"])
    idx_l, idx_u = split_labeled_unlabeled(train_set.targets.numpy(), cfg["n_labeled"], cfg["seed"])

    # Ablation éventuelle : sous-échantillonne la quantité de données non labellisées.
    if cfg.get("n_unlabeled"):
        idx_u = np.random.RandomState(cfg["seed"]).choice(idx_u, cfg["n_unlabeled"], replace=False)

    # it_l fournit les batches labellisés ; it_u fournit les versions originale et augmentée.
    it_l, it_u = get_uda_loaders(train_set, idx_l, idx_u, cfg)
    test_loader = get_test_loader(test_set)

    # --- modèle / optimiseur ---
    # Crée le même réseau SmallCNN pour toutes les expériences et l'envoie sur CPU ou GPU.
    model = SmallCNN().to(device)

    # SGD optimise les paramètres du modèle. Le poids de décroissance limite le surapprentissage.
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                          nesterov=True, weight_decay=cfg["weight_decay"])

    # EMA est optionnelle : une valeur ema_decay > 0 conserve une moyenne des poids du modèle.
    ema = EMA(model, cfg["ema_decay"]) if cfg["ema_decay"] > 0 else None

    # history conserve les mesures périodiques ; T représente le nombre total d'étapes.
    history, T = [], cfg["steps"]
    t0 = now(device)                         # début de la boucle d'entraînement
    setup_time = t0 - t_script               # chargement MNIST + création du modèle et des loaders
    eval_time = 0.0                          # temps cumulé passé dans les évaluations
    # Boucle principale : une itération correspond à une mise à jour des poids.
    for step in range(1, T + 1):
        model.train()

        # Adapte progressivement le learning rate selon une courbe cosinus si activée.
        if cfg["cosine_schedule"]:
            for g in opt.param_groups:
                g["lr"] = cosine_lr(cfg["lr"], step, T)

        # --- batch labellisé et batch non labellisé ---
        # Tire un batch contenant les vraies étiquettes et un batch non labellisé.
        x_l, y_l = next(it_l)
        x_ori, x_aug = next(it_u)

        # Transfère les quatre tenseurs vers CPU ou GPU selon l'appareil disponible.
        x_l, y_l = x_l.to(device), y_l.to(device)
        x_ori, x_aug = x_ori.to(device), x_aug.to(device)

        # --- perte supervisée (avec TSA optionnel) ---
        # TSA fournit un seuil progressif qui augmente les exemples supervisés autorisés.
        eta = tsa_threshold(step, T, 10, cfg["tsa"]) if cfg["tsa"] != "none" else None
        loss_sup, kept = supervised_loss(model(x_l), y_l, eta)

        # --- perte de consistance ---
        # La branche originale produit la cible pseudo-étiquetée sans gradient.
        # TODO P3 : BatchNorm peut nécessiter un seul forward concaténé sur [x_l, x_ori, x_aug].
        with torch.no_grad():
            logits_ori = model(x_ori)

        # La branche augmentée produit la prédiction qui doit rester cohérente avec la cible.
        logits_aug = model(x_aug)
        loss_uda, unmasked = consistency_loss(
            logits_ori, logits_aug, cfg["tau"], cfg["beta"], cfg["use_sharpening"], cfg["use_masking"])

        # La perte totale combine supervision des données labellisées et consistance UDA.
        loss = loss_sup + cfg["lambda_u"] * loss_uda
        # Remet à zéro les anciens gradients, calcule les nouveaux puis met à jour les poids.
        opt.zero_grad()
        loss.backward()
        opt.step()

        # Met éventuellement à jour les poids EMA après chaque optimisation.
        if ema:
            ema.update(model)

        # --- logging / évaluation ---
        # Évalue périodiquement, puis une dernière fois au step final.
        if step % cfg["eval_every"] == 0 or step == T:
            t_eval = now(device)
            train_time = (t_eval - t0) - eval_time        # temps d'entraînement cumulé, évaluations exclues
            eval_model = ema.shadow if ema else model
            res = evaluate(eval_model, test_loader, device)
            eval_time += now(device) - t_eval
            row = {"step": step, "loss_sup": loss_sup.item(), "loss_uda": loss_uda.item(),
                   "unmasked_rate": unmasked, "tsa_kept_rate": kept, "test_error": res["error"],
                   "train_time_s": train_time, "s_per_step": train_time / step}
            history.append(row)
            print(f"[UDA seed={cfg['seed']}] " + " | ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    # --- bilan du chronométrage ---
    total_loop = now(device) - t0
    train_time = total_loop - eval_time

    # IMPORTANT : erreur au DERNIER step (pas de sélection du meilleur step sur le test)
    final = evaluate(ema.shadow if ema else model, test_loader, device)
    final.update({"setup_time_s": setup_time, "train_time_s": train_time, "eval_time_s": eval_time,
                  "total_time_s": now(device) - t_script, "s_per_step": train_time / T})
    print(f"[UDA seed={cfg['seed']}] temps : préparation {setup_time:.1f}s | entraînement {train_time:.1f}s "
          f"({train_time / T * 1000:.1f} ms/step) | évaluations {eval_time:.1f}s | total {final['total_time_s']:.1f}s")

    name = (args.ablation.split("/")[-1].replace(".yaml", "") if args.ablation else "uda") + f"_seed{cfg['seed']}"
    save_results(cfg["out_dir"], name, cfg, history, final)


if __name__ == "__main__":
    main()
