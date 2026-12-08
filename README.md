# Projet 3 : Super-résolution ×2 (DIV2K, ESPCN)

Entrée : image basse résolution (HR réduite ×2 en bicubique). Cible : image haute résolution.
Métriques : PSNR / SSIM. Démo temps réel sur Jetson avec la caméra IMX219.

## Arborescence

```
data/div2k/{train,val,test}/{input,target}/   # créé par prepare_data.py (pas versionné)
src/
  prepare_data.py       # DIV2K HR -> paires LR/HR
  datasets.py           # dataloaders ([0,1], (B,C,H,W), crops, flips)
  models.py             # ESPCN-x2, FSRCNN-x2
  utils.py              # PSNR, SSIM, évaluation, checkpoints
  train.py              # entraînement -> src/runs/<exp>/best.pt
  evaluate.py           # eval_metrics.json + samples/
  demo_live_split.py    # démo gauche LR / droite SR + FPS
  scripts/export_onnx.py
  runs/<exp_name>/      # best.pt, eval_metrics.json, samples/, history.csv
report.md
```

## 1. Installation (PC)

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
# RTX 50xx (Blackwell) : PyTorch compilé pour CUDA 12.8 obligatoire
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Données

Télécharger et dézipper `DIV2K_train_HR.zip` (800 images) et `DIV2K_valid_HR.zip` (100 images)
depuis https://data.vision.ee.ethz.ch/cvl/DIV2K/

```bash
python src/prepare_data.py --train_hr chemin/DIV2K_train_HR --valid_hr chemin/DIV2K_valid_HR
```
Découpage : 800 train / 50 val / 50 test.

Vérifier les dataloaders :
```bash
python src/datasets.py --train
python src/datasets.py --val
```

## 3. Entraînement

Test rapide (CPU, quelques minutes) :
```bash
python src/train.py --exp_name debug --epochs 2 --limit_train 20 --limit_val 5 --workers 0
```
Vrai entraînement (GPU) :
```bash
python src/train.py --exp_name espcn_x2 --epochs 60
```
Le PSNR val doit dépasser celui du bicubique affiché à côté. Sinon, il y a un problème.

## 4. Évaluation

```bash
python src/evaluate.py --exp_name espcn_x2
python src/evaluate.py --exp_name espcn_x2 --fp16     # comparaison FP16
```

## 5. Export ONNX + benchmark

```bash
python src/scripts/export_onnx.py --weights src/runs/espcn_x2/best.pt --bench --size 256
```

## 6. Démo Jetson

Sur le Jetson, **ne pas** installer `opencv-python` ni `torch` via pip :
utiliser l'OpenCV système (compilé avec GStreamer) et la wheel PyTorch NVIDIA pour JetPack.

```bash
python src/demo_live_split.py --weights src/runs/espcn_x2/best.pt --size 256 --fp16
python src/demo_live_split.py --weights src/runs/espcn_x2/model.onnx --size 256
python src/demo_live_split.py --weights src/runs/espcn_x2/best.pt --size 128 --fp16   # plus rapide
```
TensorRT (bonus) :
```bash
/usr/src/tensorrt/bin/trtexec --onnx=src/runs/espcn_x2/model.onnx --fp16 --shapes=lr:1x3x256x256
```
