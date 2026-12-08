"""
Entraînement super-résolution x2 (ESPCN ou FSRCNN) sur DIV2K.

Sauvegarde dans src/runs/<exp_name>/ :
    best.pt        meilleur modèle (PSNR val)
    last.pt        dernier epoch
    history.csv    loss + PSNR/SSIM val par epoch

Exemples :
    # test rapide sur CPU (portable)
    python src/train.py --exp_name debug --epochs 2 --limit_train 20 --limit_val 5 --workers 0
    # vrai entraînement (RTX 5060)
    python src/train.py --exp_name espcn_x2 --epochs 60
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from datasets import build_loaders
from models import build_model, count_params
from utils import evaluate, save_checkpoint, select_device

ROOT = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/div2k")
    ap.add_argument("--exp_name", default="espcn_x2")
    ap.add_argument("--runs_dir", default=str(ROOT / "runs"))
    ap.add_argument("--model", default="espcn", choices=["espcn", "fsrcnn"])
    ap.add_argument("--no_residual", action="store_true", help="ESPCN sans branche bilinéaire")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=4, help="images par batch")
    ap.add_argument("--patches_per_image", type=int, default=8,
                    help="patchs par image -> batch effectif = batch_size x patches_per_image")
    ap.add_argument("--patch_size", type=int, default=256, help="taille du patch HR")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss", default="l1", choices=["l1", "mse"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_val", type=int, default=0)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU : {torch.cuda.get_device_name(0)}")
    else:
        print("Attention : entraînement sur CPU (lent). OK pour un test rapide.")

    out_dir = Path(args.runs_dir) / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = vars(args).copy()
    cfg["residual"] = not args.no_residual
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    train_loader, val_loader = build_loaders(
        args.data, args.scale, args.patch_size, args.patches_per_image, args.batch_size,
        args.workers, args.limit_train, args.limit_val, augment=not args.no_augment)
    print(f"Train : {len(train_loader.dataset)} images | Val : {len(val_loader.dataset)} images")

    model = build_model(args.model, args.scale, residual=cfg["residual"]).to(device)
    print(f"Modèle {args.model} : {count_params(model) / 1e6:.4f} M paramètres")

    criterion = nn.L1Loss() if args.loss == "l1" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    hist_path = out_dir / "history.csv"
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_psnr", "val_ssim",
                                "bicubic_psnr", "lr", "time_s"])

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, n_batches = 0.0, 0
        for lr_b, hr_b in train_loader:
            lr_b = lr_b.flatten(0, 1).to(device, non_blocking=True)
            hr_b = hr_b.flatten(0, 1).to(device, non_blocking=True)
            loss = criterion(model(lr_b), hr_b)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            n_batches += 1
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        train_loss = loss_sum / max(n_batches, 1)

        val = evaluate(model, val_loader, device, args.scale)
        dt = time.time() - t0
        is_best = val["psnr"] > best
        print(f"Epoch {epoch:03d}/{args.epochs} | loss {train_loss:.5f} | "
              f"val PSNR {val['psnr']:.3f} dB (bicubique {val['bicubic_psnr']:.3f}) | "
              f"SSIM {val['ssim']:.4f} | lr {cur_lr:.2e} | {dt:.1f}s" + ("  *best*" if is_best else ""))

        metrics = {"val_psnr": val["psnr"], "val_ssim": val["ssim"], "train_loss": train_loss}
        save_checkpoint(out_dir / "last.pt", model, cfg, epoch, metrics)
        if is_best:
            best = val["psnr"]
            save_checkpoint(out_dir / "best.pt", model, cfg, epoch, metrics)
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.6f}", f"{val['psnr']:.4f}",
                                    f"{val['ssim']:.5f}", f"{val['bicubic_psnr']:.4f}",
                                    f"{cur_lr:.2e}", f"{dt:.1f}"])

    print(f"\nMeilleur PSNR val : {best:.3f} dB -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
