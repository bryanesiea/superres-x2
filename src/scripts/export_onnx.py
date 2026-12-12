"""
Export ONNX du modèle + comparaison de vitesse PyTorch FP32 / FP16 / ONNX Runtime.

Exemples :
    python src/scripts/export_onnx.py --weights src/runs/espcn_x2/best.pt
    python src/scripts/export_onnx.py --weights src/runs/espcn_x2/best.pt --bench --size 256

Sur Jetson, version TensorRT FP16 (bonus) :
    /usr/src/tensorrt/bin/trtexec --onnx=model.onnx --saveEngine=model_fp16.engine --fp16 \
        --shapes=lr:1x3x256x256
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # accès à src/
from utils import load_model, select_device, sync  # noqa: E402


def bench(fn, iters, warmup=10):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return 1000.0 * (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=None, help="par défaut <dossier du .pt>/model.onnx")
    ap.add_argument("--size", type=int, default=256, help="taille LR de l'entrée (carrée)")
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--static", action="store_true", help="taille d'entrée fixe (sinon H/W dynamiques)")
    ap.add_argument("--bench", action="store_true", help="comparer PyTorch / ONNX Runtime")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = select_device(args.device)
    weights = Path(args.weights)
    out = Path(args.out) if args.out else weights.parent / "model.onnx"
    model, ckpt = load_model(weights, "cpu")
    dummy = torch.rand(1, 3, args.size, args.size)

    dyn = None if args.static else {"lr": {2: "h", 3: "w"}, "sr": {2: "H", 3: "W"}}
    kw = dict(input_names=["lr"], output_names=["sr"], opset_version=args.opset,
              dynamic_axes=dyn, do_constant_folding=True)
    try:  # PyTorch récent : forcer l'exportateur classique (TorchScript)
        torch.onnx.export(model, dummy, str(out), dynamo=False, **kw)
    except TypeError:  # PyTorch ancien (ex. Jetson) : pas d'argument dynamo
        torch.onnx.export(model, dummy, str(out), **kw)
    print(f"ONNX exporté -> {out} ({out.stat().st_size / 1024:.1f} Ko)")

    try:
        import onnxruntime as ort
    except ImportError:
        ort = None
        print("onnxruntime non installé : pas de vérification ONNX (pip install onnxruntime)")

    if ort is not None:
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        ref = model(dummy).detach().numpy()
        got = sess.run(None, {"lr": dummy.numpy()})[0]
        print(f"Vérif ONNX vs PyTorch : écart max = {np.abs(ref - got).max():.2e}")

    if not args.bench:
        return

    results = {"input_size": args.size, "device": str(device)}
    x = torch.rand(1, 3, args.size, args.size, device=device)
    model = model.to(device)
    with torch.inference_mode():
        def run32():
            model(x)
            sync(device)
        results["torch_fp32_ms"] = bench(run32, args.iters)
        if device.type == "cuda":
            m16, x16 = model.half(), x.half()

            def run16():
                m16(x16)
                sync(device)
            results["torch_fp16_ms"] = bench(run16, args.iters)
            model.float()

    if ort is not None:
        avail = ort.get_available_providers()
        xin = np.random.rand(1, 3, args.size, args.size).astype(np.float32)
        for prov in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"):
            if prov not in avail:
                continue
            try:
                s = ort.InferenceSession(str(out), providers=[prov])
                results[f"onnx_{prov.replace('ExecutionProvider', '').lower()}_ms"] = \
                    bench(lambda: s.run(None, {"lr": xin}), args.iters)
            except Exception as e:  # provider présent mais mal configuré
                print(f"{prov} indisponible : {e}")

    o = args.size * ckpt["scale"]
    print(f"\nTemps par image LR {args.size}x{args.size} -> SR {o}x{o} (x{ckpt['scale']}) :")
    for k, v in results.items():
        if k.endswith("_ms"):
            print(f"  {k:28s} {v:8.2f} ms  ({1000.0 / v:6.1f} FPS)")
    bench_path = weights.parent / f"bench_{args.size}_{device.type}.json"
    bench_path.write_text(json.dumps(results, indent=2))
    print(f"-> {bench_path}")


if __name__ == "__main__":
    main()
