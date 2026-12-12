"""
Démo temps réel : à gauche l'entrée basse résolution, à droite la sortie SR x2.

Pipeline par image :
    caméra -> crop carré central -> réduction à 2*size (vue "HR")
           -> réduction x2 à size x size (entrée LR) -> modèle -> SR 2*size
    Gauche : LR agrandie (plus proche voisin par défaut, pour voir les pixels)
    Droite : sortie SR
    Overlay : FPS et temps d'inférence.

Exemples :
    # Jetson + caméra IMX219 (CSI, GStreamer)
    python src/demo_live_split.py --weights src/runs/espcn_x2/best.pt --size 256 --fp16
    # ONNX Runtime
    python src/demo_live_split.py --weights src/runs/espcn_x2/model.onnx --size 256
    # Test sur PC avec une webcam USB ou une vidéo
    python src/demo_live_split.py --weights src/runs/espcn_x2/best.pt --source 0
    python src/demo_live_split.py --weights src/runs/espcn_x2/best.pt --source video.mp4

Touches : q / Échap = quitter, s = capture d'écran.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def gstreamer_pipeline(width=1280, height=720, fps=30, flip=0, sensor_id=0):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, framerate={fps}/1 ! "
        f"nvvidconv flip-method={flip} ! video/x-raw, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! appsink drop=1 max-buffers=1"
    )


def open_source(args):
    if args.source == "gst":
        cap = cv2.VideoCapture(gstreamer_pipeline(args.cam_w, args.cam_h, args.cam_fps, args.flip),
                               cv2.CAP_GSTREAMER)
        if cap.isOpened():
            print("Caméra CSI ouverte via GStreamer")
            return cap
        print("GStreamer indisponible -> repli sur cv2.VideoCapture(0)")
        return cv2.VideoCapture(0)
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
        # sinon OpenCV lit souvent en 640x480 par défaut
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_h)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Webcam {args.source} : {w}x{h}")
        return cap
    return cv2.VideoCapture(args.source)


class TorchRunner:
    def __init__(self, weights, fp16):
        import torch
        from utils import load_model
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ckpt = load_model(weights, self.device)
        self.scale = int(ckpt["scale"])
        self.half = fp16 and self.device.type == "cuda"
        if self.half:
            self.model.half()
        print(f"Backend PyTorch sur {self.device} ({'FP16' if self.half else 'FP32'})")

    def __call__(self, rgb):
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None]
            x = x.half() if self.half else x.float()
            y = self.model(x.div_(255.0)).clamp_(0, 1).mul_(255.0)
            return y[0].permute(1, 2, 0).byte().cpu().numpy()


class OnnxRunner:
    def __init__(self, weights, fp16):
        import onnxruntime as ort
        avail = ort.get_available_providers()
        provs = []
        if "TensorrtExecutionProvider" in avail:
            provs.append(("TensorrtExecutionProvider", {"trt_fp16_enable": bool(fp16)}))
        for p in ("CUDAExecutionProvider", "CPUExecutionProvider"):
            if p in avail:
                provs.append(p)
        self.sess = ort.InferenceSession(str(weights), providers=provs)
        print(f"Backend ONNX Runtime : {self.sess.get_providers()}")
        probe = self.sess.run(None, {"lr": np.zeros((1, 3, 16, 16), np.float32)})[0]
        self.scale = probe.shape[2] // 16  # facteur d'échelle détecté

    def __call__(self, rgb):
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        y = self.sess.run(None, {"lr": x})[0][0]
        return (np.clip(y, 0, 1) * 255.0 + 0.5).astype(np.uint8).transpose(1, 2, 0)


def center_square(frame, zoom=1.0):
    h, w = frame.shape[:2]
    s = max(16, int(min(h, w) / max(zoom, 1.0)))
    y, x = (h - s) // 2, (w - s) // 2
    return frame[y:y + s, x:x + s]


def put_label(img, text, org, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help=".pt (PyTorch) ou .onnx")
    ap.add_argument("--size", type=int, default=256,
                    help="taille LR d'inférence (sortie = size x facteur du modèle)")
    ap.add_argument("--source", default="gst", help="gst (CSI), index webcam (0) ou chemin vidéo")
    ap.add_argument("--cam_w", type=int, default=1280)
    ap.add_argument("--cam_h", type=int, default=720)
    ap.add_argument("--cam_fps", type=int, default=30)
    ap.add_argument("--flip", type=int, default=0, help="flip-method nvvidconv (0-7)")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--left", default="nearest", choices=["nearest", "bicubic"],
                    help="agrandissement de l'image LR affichée à gauche")
    ap.add_argument("--zoom", type=float, default=1.0,
                    help="zoom numérique au centre de l'image (ex. 2 = zone 2x plus petite)")
    ap.add_argument("--view", type=int, default=512,
                    help="taille d'affichage de chaque moitié (px), texte net")
    args = ap.parse_args()

    weights = Path(args.weights)
    runner = OnnxRunner(weights, args.fp16) if weights.suffix == ".onnx" else TorchRunner(weights, args.fp16)
    cap = open_source(args)
    if not cap.isOpened():
        raise SystemExit("Impossible d'ouvrir la source vidéo")

    scale = runner.scale
    out_size = args.size * scale
    left_interp = cv2.INTER_NEAREST if args.left == "nearest" else cv2.INTER_CUBIC
    fps_ema, infer_ema, n_shot = 0.0, 0.0, 0
    win = f"SR x{scale} | gauche: entree LR | droite: sortie SR"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    t_prev = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Fin du flux")
            break
        sq = center_square(frame, args.zoom)
        hr_view = cv2.resize(sq, (out_size, out_size), interpolation=cv2.INTER_AREA)
        lr = cv2.resize(hr_view, (args.size, args.size), interpolation=cv2.INTER_AREA)

        t0 = time.perf_counter()
        sr_rgb = runner(cv2.cvtColor(lr, cv2.COLOR_BGR2RGB))
        infer_ms = 1000.0 * (time.perf_counter() - t0)
        sr = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR)

        # agrandissement d'affichage (entier, plus proche voisin) AVANT le texte
        view = max(out_size, args.view - args.view % out_size)
        left = cv2.resize(lr, (out_size, out_size), interpolation=left_interp)
        left = cv2.resize(left, (view, view), interpolation=cv2.INTER_NEAREST)
        right = cv2.resize(sr, (view, view), interpolation=cv2.INTER_NEAREST)
        canvas = np.hstack([left, right])

        now = time.perf_counter()
        fps = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now
        fps_ema = fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * fps
        infer_ema = infer_ms if infer_ema == 0 else 0.9 * infer_ema + 0.1 * infer_ms

        put_label(canvas, f"Entree LR {args.size}x{args.size}", (10, 25))
        put_label(canvas, f"Sortie SR x{scale} {out_size}x{out_size}", (view + 10, 25))
        put_label(canvas, f"FPS {fps_ema:5.1f} | inference {infer_ema:5.1f} ms",
                  (10, view - 12))
        cv2.imshow(win, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            n_shot += 1
            cv2.imwrite(f"demo_capture_{n_shot}.png", canvas)
            print(f"Capture -> demo_capture_{n_shot}.png")

    print(f"FPS moyen (EMA) : {fps_ema:.1f} | inférence : {infer_ema:.1f} ms")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()