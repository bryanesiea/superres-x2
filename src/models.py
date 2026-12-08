"""
Modèles de super-résolution x2 légers.

- ESPCN : 3 convolutions + PixelShuffle (sub-pixel). Rapide sur Jetson.
  Option residual : la sortie = upsampling bilinéaire + correction apprise,
  ce qui accélère la convergence.
- FSRCNN : extraction / shrink / mapping / expand + déconvolution.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ESPCN(nn.Module):
    def __init__(self, scale=2, channels=3, f1=64, f2=32, residual=True):
        super().__init__()
        self.scale = scale
        self.residual = residual
        self.body = nn.Sequential(
            nn.Conv2d(channels, f1, 5, padding=2), nn.Tanh(),
            nn.Conv2d(f1, f2, 3, padding=1), nn.Tanh(),
            nn.Conv2d(f2, channels * scale ** 2, 3, padding=1),
        )
        self.shuffle = nn.PixelShuffle(scale)
        last = self.body[-1]
        if residual:  # démarre proche de l'upsampling bilinéaire
            nn.init.normal_(last.weight, std=1e-3)
            nn.init.zeros_(last.bias)

    def forward(self, x):
        out = self.shuffle(self.body(x))
        if self.residual:
            out = out + F.interpolate(x, scale_factor=self.scale, mode="bilinear",
                                      align_corners=False)
        return out


class FSRCNN(nn.Module):
    def __init__(self, scale=2, channels=3, d=56, s=12, m=4):
        super().__init__()
        layers = [nn.Conv2d(channels, d, 5, padding=2), nn.PReLU(d),
                  nn.Conv2d(d, s, 1), nn.PReLU(s)]
        for _ in range(m):
            layers += [nn.Conv2d(s, s, 3, padding=1), nn.PReLU(s)]
        layers += [nn.Conv2d(s, d, 1), nn.PReLU(d)]
        self.body = nn.Sequential(*layers)
        self.deconv = nn.ConvTranspose2d(d, channels, 9, stride=scale, padding=4,
                                         output_padding=scale - 1)
        nn.init.normal_(self.deconv.weight, std=1e-3)
        nn.init.zeros_(self.deconv.bias)

    def forward(self, x):
        return self.deconv(self.body(x))


def build_model(name, scale=2, residual=True):
    name = name.lower()
    if name == "espcn":
        return ESPCN(scale=scale, residual=residual)
    if name == "fsrcnn":
        return FSRCNN(scale=scale)
    raise ValueError(f"Modèle inconnu : {name} (espcn | fsrcnn)")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for n in ("espcn", "fsrcnn"):
        m = build_model(n)
        y = m(torch.rand(1, 3, 64, 64))
        print(f"{n}: {count_params(m) / 1e6:.4f} M params, 64x64 -> {tuple(y.shape[-2:])}")
