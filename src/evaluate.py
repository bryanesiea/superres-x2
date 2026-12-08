"""
Évaluation sur le split test : PSNR / SSIM (canal Y, bord de `scale` pixels
ignoré, convention standard en SR) du modèle ET du bicubique de référence.

Écrit dans src/runs/<exp_name>/ :
    eval_metrics.json
    samples/<nom>.png   (LR agrandie | bicubique | SR | HR, sur un crop central)

Exemple :
    python src/evaluate.py --exp_name espcn_x2
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from datasets import PairedSRDataset
from models import count_params
from utils import bicubic_up, evaluate, load_model, psnr, select_device

ROOT = Path(__file__).resolve().parent


def to_pil(t):
    arr = (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(arr)


def center_crop(t, size):
    h, w = t.shape[-2:]
    size = min(size, h, w)
    y, x = (h - size) // 2, (w - size) // 2
    return t[..., y:y + size, x:x + size]


@torch.no_grad()
def save_samples(model, ds, device, scale, out_dir, n, crop):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(min(n, len(ds))):
        lr, hr, name = ds[i]
        lr_b, hr_b = lr[None].to(device), hr[None].to(device)
        sr = model(lr_b).clamp(0, 1)
        bic = bicubic_up(lr_b, scale)
        near = F.interpolate(lr_b, scale_factor=scale, mode="nearest")
        p_sr = psnr(sr, hr_b, scale).item()
        p_bic = psnr(bic, hr_b, scale).item()
        tiles = [("LR (entrée)", near), (f"Bicubique {p_bic:.2f} dB", bic),
                 (f"SR {p_sr:.2f} dB", sr), ("HR (cible)", hr_b)]
        imgs = [to_pil(center_crop(t[0], crop)) for _, t in tiles]
        w, h = imgs[0].size
        band = 22
        canvas = Image.new("RGB", (w * len(imgs), h + band), "white")
        draw = ImageDraw.Draw(canvas)
        for j, ((label, _), im) in enumerate(zip(tiles, imgs)):
            canvas.paste(im, (j * w, band))
            draw.text((j * w + 5, 4), label, fill="black")
        canvas.save(out_dir / f"{Path(name).stem}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/div2k")
    ap.add_argument("--exp_name", default="espcn_x2")
    ap.add_argument("--runs_dir", default=str(ROOT / "runs"))
    ap.add_argument("--weights", default=None, help="par défaut runs/<exp>/best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_samples", type=int, default=12)
    ap.add_argument("--crop", type=int, default=256, help="taille du crop HR des exemples")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fp16", action="store_true", help="inférence en FP16 (GPU)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = select_device(args.device)
    run_dir = Path(args.runs_dir) / args.exp_name
    weights = Path(args.weights) if args.weights else run_dir / "best.pt"
    model, ckpt = load_model(weights, device)
    scale = ckpt["scale"]
    half = args.fp16 and device.type == "cuda"

    ds = PairedSRDataset(args.data, args.split, scale, train=False, limit=args.limit)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)

    if half:
        model.half()
    res = evaluate(model, loader, device, scale, half=half, keep_per_image=True)
    model.float()

    summary = {
        "model": ckpt["model_name"], "scale": scale, "params": count_params(model),
        "weights": str(weights), "epoch": ckpt.get("epoch"), "split": args.split,
        "device": str(device), "precision": "fp16" if half else "fp32",
        "metric_note": "PSNR/SSIM sur le canal Y, bord de `scale` px ignoré",
        **res,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2))

    print(f"{args.split} ({res['n_images']} images)")
    print(f"  SR        : PSNR {res['psnr']:.3f} dB | SSIM {res['ssim']:.4f}")
    print(f"  Bicubique : PSNR {res['bicubic_psnr']:.3f} dB | SSIM {res['bicubic_ssim']:.4f}")
    print(f"  Gain      : {res['psnr'] - res['bicubic_psnr']:+.3f} dB")
    print(f"  Temps moyen : {res['avg_ms_per_image']:.2f} ms/image ({summary['precision']})")

    save_samples(model, ds, device, scale, run_dir / "samples", args.n_samples, args.crop)
    print(f"Métriques -> {run_dir / 'eval_metrics.json'}")
    print(f"Exemples  -> {run_dir / 'samples'}")


if __name__ == "__main__":
    main()
