"""
Prépare le dataset apparié LR/HR à partir des images HR de DIV2K.

LR = HR réduite x2 en bicubique (PIL). Les dimensions HR sont d'abord
recadrées pour être divisibles par le facteur d'échelle (mod-crop).

Structure produite :
    data/div2k/{train,val,test}/{input,target}/<nom>.png
    input  = image basse résolution (LR)
    target = image haute résolution (HR)

Exemple :
    python src/prepare_data.py --train_hr DIV2K_train_HR --valid_hr DIV2K_valid_HR
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        sys.exit(f"Dossier introuvable : {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def make_pair(job):
    src, dst_in, dst_tg, scale = job
    hr = Image.open(src).convert("RGB")
    w, h = hr.size
    w2, h2 = w - w % scale, h - h % scale
    if (w2, h2) != (w, h):
        hr = hr.crop((0, 0, w2, h2))
    lr = hr.resize((w2 // scale, h2 // scale), BICUBIC)
    name = src.stem + ".png"
    hr.save(Path(dst_tg) / name, compress_level=1)
    lr.save(Path(dst_in) / name, compress_level=1)
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_hr", required=True, help="dossier DIV2K_train_HR (800 images)")
    ap.add_argument("--valid_hr", required=True, help="dossier DIV2K_valid_HR (100 images)")
    ap.add_argument("--out", default="data/div2k", help="dossier de sortie")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--n_val", type=int, default=50,
                    help="nb d'images de DIV2K_valid pour val ; le reste va dans test")
    ap.add_argument("--limit", type=int, default=0,
                    help="ne garder que N images par split (test rapide), 0 = tout")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    train_imgs = list_images(args.train_hr)
    valid_imgs = list_images(args.valid_hr)
    splits = {
        "train": train_imgs,
        "val": valid_imgs[: args.n_val],
        "test": valid_imgs[args.n_val:],
    }

    out = Path(args.out)
    jobs = []
    for split, imgs in splits.items():
        if args.limit:
            imgs = imgs[: args.limit]
        d_in, d_tg = out / split / "input", out / split / "target"
        d_in.mkdir(parents=True, exist_ok=True)
        d_tg.mkdir(parents=True, exist_ok=True)
        jobs += [(p, d_in, d_tg, args.scale) for p in imgs]
        print(f"{split:5s}: {len(imgs)} images")

    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(make_pair, jobs), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} paires écrites")
    print(f"Terminé -> {out.resolve()}")


if __name__ == "__main__":
    main()
