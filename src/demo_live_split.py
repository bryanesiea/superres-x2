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

Mode rideau plein écran (une seule grande image, ligne de séparation au milieu) :
    python src/demo_live_split.py --weights src/runs/espcn_x2/best.pt --source 0 --size 512 --wipe --fullscreen

Démo 1080p (image entière dégradée volontairement, puis remontée par la SR) :
    python src/demo_live_split.py --weights src/runs/espcn_x2/best.pt --source 0 --full \
        --cam_w 1920 --cam_h 1080 --wipe --fullscreen --fp16

Touches : q / Échap = quitter, s = capture d'écran, a / d = déplacer la ligne (mode rideau),
          o = afficher l'original à droite (comparaison avec la vraie image 1080p).
"""
import argparse
import os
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
        idx = int(args.source)
        # Windows : DirectShow respecte mieux la résolution demandée (iVCam, webcams USB)
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        best = None
        for be in backends:
            cap = cv2.VideoCapture(idx, be)
            if not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_h)
            ok, fr = cap.read()  # la vraie taille est celle de l'image reçue
            if not ok:
                cap.release()
                continue
            h, w = fr.shape[:2]
            print(f"Webcam {idx} via {cap.getBackendName()} : {w}x{h}")
            if w >= args.cam_w and h >= args.cam_h:
                if best is not None:
                    best.release()
                return cap
            if best is None or w * h > best_px:
                if best is not None:
                    best.release()
                best, best_px = cap, w * h
            else:
                cap.release()
        if best is not None:
            print(f"Attention : résolution {args.cam_w}x{args.cam_h} non obtenue. "
                  f"Vérifie la résolution dans les réglages de la caméra (iVCam).")
            return best
        return cv2.VideoCapture(idx)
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
        # DirectML = GPU intégré Intel/AMD sous Windows (pip install onnxruntime-directml)
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
            if p in avail:
                provs.append(p)
        so = ort.SessionOptions()
        if "DmlExecutionProvider" in avail:
            so.enable_mem_pattern = False  # requis par DirectML
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(str(weights), sess_options=so, providers=provs)
        print(f"Backend ONNX Runtime : {self.sess.get_providers()}")
        probe = self.sess.run(None, {"lr": np.zeros((1, 3, 16, 16), np.float32)})[0]
        self.scale = probe.shape[2] // 16  # facteur d'échelle détecté

    def __call__(self, rgb):
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        y = self.sess.run(None, {"lr": x})[0][0]
        return (np.clip(y, 0, 1) * 255.0 + 0.5).astype(np.uint8).transpose(1, 2, 0)


def trim_black(frame, thr=16):
    """Retire les bandes noires (ex. vidéo verticale envoyée en 16:9 par iVCam)."""
    small = cv2.resize(frame, (frame.shape[1] // 4, frame.shape[0] // 4),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    cols = np.where(gray.max(axis=0) > thr)[0]
    rows = np.where(gray.max(axis=1) > thr)[0]
    if len(cols) < 4 or len(rows) < 4:  # image (presque) noire : on ne touche à rien
        return frame
    x0, x1 = cols[0] * 4, (cols[-1] + 1) * 4
    y0, y1 = rows[0] * 4, (rows[-1] + 1) * 4
    return frame[y0:y1, x0:x1]


def center_square(frame, zoom=1.0):
    h, w = frame.shape[:2]
    s = max(16, int(min(h, w) / max(zoom, 1.0)))
    y, x = (h - s) // 2, (w - s) // 2
    return frame[y:y + s, x:x + s]


def screen_aspect():
    """Rapport largeur/hauteur de l'écran (Windows), 16/9 par défaut."""
    try:
        import ctypes
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0) / u.GetSystemMetrics(1)
    except Exception:
        return 16 / 9


def pad_to_aspect(img, aspect):
    """Ajoute des bandes noires pour garder les proportions en plein écran."""
    h, w = img.shape[:2]
    tw = int(round(h * aspect))
    if tw > w:
        p = tw - w
        return cv2.copyMakeBorder(img, 0, 0, p // 2, p - p // 2, cv2.BORDER_CONSTANT, value=0)
    th = int(round(w / aspect))
    if th > h:
        p = th - h
        return cv2.copyMakeBorder(img, p // 2, p - p // 2, 0, 0, cv2.BORDER_CONSTANT, value=0)
    return img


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
    ap.add_argument("--wipe", action="store_true",
                    help="mode rideau : une seule image, LR à gauche de la ligne, SR à droite "
                         "(touches a / d pour déplacer la ligne)")
    ap.add_argument("--fullscreen", action="store_true", help="plein écran")
    ap.add_argument("--full", action="store_true",
                    help="image entière de la caméra (ex. 1080p) au lieu d'un carré : "
                         "dégradée à 1/facteur puis remontée par la SR")
    ap.add_argument("--keep_bars", action="store_true",
                    help="ne pas retirer automatiquement les bandes noires de la source")
    args = ap.parse_args()

    weights = Path(args.weights)
    runner = OnnxRunner(weights, args.fp16) if weights.suffix == ".onnx" else TorchRunner(weights, args.fp16)
    cap = open_source(args)
    if not cap.isOpened():
        raise SystemExit("Impossible d'ouvrir la source vidéo")

    scale = runner.scale
    left_interp = cv2.INTER_NEAREST if args.left == "nearest" else cv2.INTER_CUBIC
    fps_ema, infer_ema, n_shot = 0.0, 0.0, 0
    win = f"SR x{scale} | gauche: entree degradee | droite: sortie SR"
    split = 0.5          # position de la ligne en mode rideau
    show_orig = False    # touche o : afficher l'original à droite au lieu de la SR
    aspect = screen_aspect()
    if args.fullscreen:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    t_prev = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Fin du flux")
            break
        if not args.keep_bars:
            frame = trim_black(frame)

        if args.full:
            # image entière de la caméra (ex. 1920x1080) = référence HR
            h, w = frame.shape[:2]
            hr_view = frame[: h - h % scale, : w - w % scale]
        else:
            out_size = args.size * scale
            sq = center_square(frame, args.zoom)
            hr_view = cv2.resize(sq, (out_size, out_size), interpolation=cv2.INTER_AREA)
        H, W = hr_view.shape[:2]
        # dégradation volontaire : résolution divisée par le facteur du modèle
        lr = cv2.resize(hr_view, (W // scale, H // scale), interpolation=cv2.INTER_AREA)

        t0 = time.perf_counter()
        sr_rgb = runner(cv2.cvtColor(lr, cv2.COLOR_BGR2RGB))
        infer_ms = 1000.0 * (time.perf_counter() - t0)
        sr = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR)

        # agrandissement d'affichage (entier, plus proche voisin) AVANT le texte
        k = 1 if args.full else max(1, args.view // W)
        left = cv2.resize(lr, (W, H), interpolation=left_interp)
        right = hr_view if show_orig else sr
        if k > 1:
            left = cv2.resize(left, (W * k, H * k), interpolation=cv2.INTER_NEAREST)
            right = cv2.resize(right, (W * k, H * k), interpolation=cv2.INTER_NEAREST)
        dh, dw = left.shape[:2]
        if args.wipe:
            # une seule image : entrée dégradée à gauche de la ligne, SR à droite
            x = int(dw * split)
            canvas = right.copy()
            canvas[:, :x] = left[:, :x]
            cv2.line(canvas, (x, 0), (x, dh - 1), (255, 255, 255), 2)
            # étiquette SR sur une 2e ligne pour ne jamais chevaucher celle de gauche
            lr_lab, sr_lab = (10, 25), (max(10, min(x + 10, dw - 300)), 55)
        else:
            canvas = np.hstack([left, right])
            lr_lab, sr_lab = (10, 25), (dw + 10, 25)

        now = time.perf_counter()
        fps = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now
        fps_ema = fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * fps
        infer_ema = infer_ms if infer_ema == 0 else 0.9 * infer_ema + 0.1 * infer_ms

        put_label(canvas, f"Entree degradee {lr.shape[1]}x{lr.shape[0]}", lr_lab)
        right_txt = f"Original {W}x{H}" if show_orig else f"Sortie SR x{scale} {W}x{H}"
        put_label(canvas, right_txt, sr_lab)
        put_label(canvas, f"FPS {fps_ema:5.1f} | inference {infer_ema:5.1f} ms", (10, dh - 12))
        cv2.imshow(win, pad_to_aspect(canvas, aspect) if args.fullscreen else canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("a"):
            split = max(0.0, split - 0.05)
        if key == ord("d"):
            split = min(1.0, split + 0.05)
        if key == ord("o"):
            show_orig = not show_orig
        if key == ord("s"):
            n_shot += 1
            ok_w = cv2.imwrite(f"demo_capture_{n_shot}.png", canvas)
            print(f"Capture -> demo_capture_{n_shot}.png" if ok_w else "Echec de la capture")

    print(f"FPS moyen (EMA) : {fps_ema:.1f} | inférence : {infer_ema:.1f} ms")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
