"""
Dataset apparié LR/HR pour la super-résolution.

- Tenseurs float dans [0,1], format (B,C,H,W).
- Train : crops aléatoires alignés (patch HR de taille fixe, ex. 256 ;
  patch LR = 256/scale), flips horizontal/vertical optionnels.
  Plusieurs patchs sont tirés par image chargée pour ne pas être limité
  par la lecture des gros PNG de DIV2K.
- Val/test : images entières (batch_size=1 car les tailles varient).

Vérification rapide :
    python src/datasets.py --train
    python src/datasets.py --val
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def to_tensor(arr):
    """HWC uint8 -> CHW float32 dans [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float().div_(255.0)


class PairedSRDataset(Dataset):
    def __init__(self, root, split, scale=2, patch_size=256, patches_per_image=8,
                 train=True, augment=True, limit=0):
        self.inp_dir = Path(root) / split / "input"
        self.tgt_dir = Path(root) / split / "target"
        if not self.inp_dir.is_dir() or not self.tgt_dir.is_dir():
            raise FileNotFoundError(f"Il manque {self.inp_dir} ou {self.tgt_dir} "
                                    f"(as-tu lancé prepare_data.py ?)")
        names = sorted(p.name for p in self.inp_dir.iterdir() if p.suffix.lower() in EXTS)
        missing = [n for n in names if not (self.tgt_dir / n).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} cibles manquantes, ex. {missing[:3]}")
        if limit:
            names = names[:limit]
        if not names:
            raise RuntimeError(f"Aucune image dans {self.inp_dir}")
        if patch_size % scale:
            raise ValueError("patch_size doit être divisible par scale")
        self.names = names
        self.scale = scale
        self.patch_size = patch_size
        self.k = patches_per_image
        self.train = train
        self.augment = augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        lr = load_rgb(self.inp_dir / name)
        hr = load_rgb(self.tgt_dir / name)
        s = self.scale
        if hr.shape[0] != lr.shape[0] * s or hr.shape[1] != lr.shape[1] * s:
            raise ValueError(f"{name}: tailles LR {lr.shape} / HR {hr.shape} incohérentes")

        if not self.train:
            return to_tensor(lr), to_tensor(hr), name

        ps = self.patch_size // s
        h, w = lr.shape[:2]
        if h < ps or w < ps:
            raise ValueError(f"{name}: image LR {w}x{h} plus petite que le patch {ps}")
        lrs, hrs = [], []
        for _ in range(self.k):
            y = random.randint(0, h - ps)
            x = random.randint(0, w - ps)
            lp = lr[y:y + ps, x:x + ps]
            hp = hr[y * s:(y + ps) * s, x * s:(x + ps) * s]
            if self.augment:
                if random.random() < 0.5:
                    lp, hp = lp[:, ::-1], hp[:, ::-1]
                if random.random() < 0.5:
                    lp, hp = lp[::-1], hp[::-1]
            lrs.append(to_tensor(lp))
            hrs.append(to_tensor(hp))
        # (K,C,h,w) ; la boucle d'entraînement aplatit (B,K,...) -> (B*K,...)
        return torch.stack(lrs), torch.stack(hrs)


def build_loaders(root, scale=2, patch_size=256, patches_per_image=8, batch_size=4,
                  workers=4, limit_train=0, limit_val=0, augment=True):
    train_ds = PairedSRDataset(root, "train", scale, patch_size, patches_per_image,
                               train=True, augment=augment, limit=limit_train)
    val_ds = PairedSRDataset(root, "val", scale, train=False, limit=limit_val)
    common = dict(num_workers=workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=workers > 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              drop_last=len(train_ds) > batch_size, **common)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, **common)
    return train_loader, val_loader


def _preview(args):
    from PIL import Image as PILImage
    split = "train" if args.train else "val"
    ds = PairedSRDataset(args.data, split, args.scale, args.patch_size, 4,
                         train=args.train, limit=8)
    item = ds[0]
    lr, hr = item[0], item[1]
    if args.train:
        print(f"[train] {len(ds)} images | LR patchs {tuple(lr.shape)} | HR patchs {tuple(hr.shape)}")
        lr0, hr0 = lr[0], hr[0]
    else:
        print(f"[val] {len(ds)} images | LR {tuple(lr.shape)} | HR {tuple(hr.shape)} | {item[2]}")
        lr0, hr0 = lr, hr
    print(f"min/max LR = {lr.min():.3f}/{lr.max():.3f}, HR = {hr.min():.3f}/{hr.max():.3f}")
    lr_up = torch.nn.functional.interpolate(lr0[None], scale_factor=args.scale, mode="nearest")[0]
    grid = torch.cat([lr_up, hr0], dim=2).clamp(0, 1)
    arr = (grid.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    out = Path(f"preview_{split}.png")
    PILImage.fromarray(arr).save(out)
    print(f"Aperçu (gauche LR agrandie, droite HR) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--train", action="store_true")
    g.add_argument("--val", action="store_true")
    ap.add_argument("--data", default="data/div2k")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--patch_size", type=int, default=256)
    _preview(ap.parse_args())
