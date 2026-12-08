"""Métriques (PSNR / SSIM), évaluation et chargement de checkpoints."""
import time

import torch
import torch.nn.functional as F

from models import build_model


# ---------------------------------------------------------------- métriques
def rgb_to_y(x):
    """RGB [0,1] (B,3,H,W) -> luminance Y (BT.601), convention standard en SR."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return (16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def _prep(sr, hr, shave, y_only):
    sr = sr.clamp(0, 1).float()
    hr = hr.float()
    if y_only and sr.size(1) == 3:
        sr, hr = rgb_to_y(sr), rgb_to_y(hr)
    if shave:
        sr = sr[..., shave:-shave, shave:-shave]
        hr = hr[..., shave:-shave, shave:-shave]
    return sr, hr


def psnr(sr, hr, shave=2, y_only=True):
    """PSNR par image (tenseur (B,)), en dB."""
    sr, hr = _prep(sr, hr, shave, y_only)
    mse = ((sr - hr) ** 2).flatten(1).mean(1)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gauss_window(size, sigma, channels, device):
    c = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim(sr, hr, shave=2, y_only=True, win=11, sigma=1.5):
    """SSIM par image (tenseur (B,)), fenêtre gaussienne 11x11, sigma 1.5."""
    sr, hr = _prep(sr, hr, shave, y_only)
    ch = sr.size(1)
    w = _gauss_window(win, sigma, ch, sr.device)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1 = F.conv2d(sr, w, groups=ch)
    mu2 = F.conv2d(hr, w, groups=ch)
    s11 = F.conv2d(sr * sr, w, groups=ch) - mu1 ** 2
    s22 = F.conv2d(hr * hr, w, groups=ch) - mu2 ** 2
    s12 = F.conv2d(sr * hr, w, groups=ch) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return m.flatten(1).mean(1)


def bicubic_up(lr, scale):
    return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False).clamp(0, 1)


# -------------------------------------------------------------- évaluation
@torch.no_grad()
def evaluate(model, loader, device, scale, half=False, keep_per_image=False):
    """Retourne PSNR/SSIM moyens du modèle et du bicubique, + temps moyen."""
    model.eval()
    keys = ("psnr", "ssim", "bicubic_psnr", "bicubic_ssim")
    sums = dict.fromkeys(keys, 0.0)
    per_image, n, t_total = [], 0, 0.0
    for lr, hr, names in loader:
        lr, hr = lr.to(device), hr.to(device)
        x = lr.half() if half else lr
        sync(device)
        t0 = time.perf_counter()
        sr = model(x).float().clamp(0, 1)
        sync(device)
        t_total += time.perf_counter() - t0
        bic = bicubic_up(lr, scale)
        vals = {
            "psnr": psnr(sr, hr, scale), "ssim": ssim(sr, hr, scale),
            "bicubic_psnr": psnr(bic, hr, scale), "bicubic_ssim": ssim(bic, hr, scale),
        }
        for i in range(lr.size(0)):
            row = {k: float(v[i]) for k, v in vals.items()}
            for k in keys:
                sums[k] += row[k]
            if keep_per_image:
                per_image.append({"name": names[i], **row})
            n += 1
    res = {k: sums[k] / max(n, 1) for k in keys}
    res["n_images"] = n
    res["avg_ms_per_image"] = 1000.0 * t_total / max(n, 1)
    if keep_per_image:
        res["per_image"] = per_image
    return res


# ------------------------------------------------------------------ divers
def select_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def save_checkpoint(path, model, cfg, epoch, metrics):
    torch.save({
        "state_dict": model.state_dict(),
        "model_name": cfg["model"],
        "scale": cfg["scale"],
        "residual": cfg.get("residual", True),
        "epoch": epoch,
        "metrics": metrics,
        "config": cfg,
    }, path)


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["model_name"], scale=ckpt["scale"],
                        residual=ckpt.get("residual", True))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
