"""
Exporte les poids des modèles ESPCN pour la démo web (iPhone / Safari).

Écrit docs/models/espcn_x2.json et docs/models/espcn_x4.json.

Exemple :
    python src/scripts/export_web.py
    python src/scripts/export_web.py --x2 src/runs/espcn_x2/best.pt --x4 src/runs/espcn_x4/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils import load_model  # noqa: E402


def export(pt, out):
    model, ckpt = load_model(pt, "cpu")
    if ckpt["model_name"] != "espcn":
        raise SystemExit(f"{pt} : seul ESPCN est supporté par la démo web")
    convs = [m for m in model.body if m.__class__.__name__ == "Conv2d"]
    acts = ["tanh", "tanh", "none"]
    layers = [{
        "shape": list(c.weight.shape),
        "w": [round(float(v), 7) for v in c.weight.detach().flatten()],
        "b": [round(float(v), 7) for v in c.bias.detach().flatten()],
        "act": a,
    } for c, a in zip(convs, acts)]
    data = {"scale": int(ckpt["scale"]), "residual": bool(ckpt.get("residual", True)), "layers": layers}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    n = sum(len(l["w"]) + len(l["b"]) for l in layers)
    print(f"{pt} -> {out} ({n} paramètres, x{data['scale']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x2", default=str(ROOT / "src/runs/espcn_x2/best.pt"))
    ap.add_argument("--x4", default=str(ROOT / "src/runs/espcn_x4/best.pt"))
    ap.add_argument("--out", default=str(ROOT / "docs/models"))
    args = ap.parse_args()
    export(Path(args.x2), Path(args.out) / "espcn_x2.json")
    export(Path(args.x4), Path(args.out) / "espcn_x4.json")


if __name__ == "__main__":
    main()
