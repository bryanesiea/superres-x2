# Rapport : Super-résolution ×2

**Données et prétraitement.** DIV2K : 800 images HR pour l'entraînement ; les 100 images de validation
officielles sont coupées en 50 val / 50 test. Les images LR sont créées en réduisant les HR ×2 en
bicubique (PIL), après recadrage des dimensions HR à un multiple de 2. Entraînement sur des patchs
aléatoires alignés (HR 256×256 / LR 128×128, 8 patchs par image), avec flips horizontal et vertical.
Tenseurs dans [0,1].

**Modèle et loss.** ESPCN-x2 : conv 5×5 (64) → conv 3×3 (32) → conv 3×3 (12) → PixelShuffle ×2,
activations tanh, plus une branche résiduelle (upsampling bilinéaire de l'entrée).
**[XX] k paramètres.** Loss L1, Adam (lr 1e-3, cosine), [XX] epochs, batch effectif 32 patchs.

**Résultats (test, 50 images, PSNR/SSIM sur le canal Y).**

| Méthode | PSNR (dB) | SSIM |
|---|---|---|
| Bicubique | [XX] | [XX] |
| ESPCN-x2 | [XX] | [XX] |

Exemples qualitatifs : `src/runs/espcn_x2/samples/`.

**Jetson et démo.** Caméra IMX219 (GStreamer). Chaque image est recadrée, réduite à [size]×[size]
(entrée LR), puis passée au modèle. À gauche : l'entrée LR, à droite : la sortie SR ×2, avec les FPS.

| Configuration (Jetson [modèle]) | Temps inférence | FPS démo |
|---|---|---|
| PyTorch FP32, size 256 | [XX] ms | [XX] |
| PyTorch FP16, size 256 | [XX] ms | [XX] |
| ONNX Runtime, size 256 | [XX] ms | [XX] |
| PyTorch FP16, size 128 | [XX] ms | [XX] |

**Leçons précision / vitesse.**
1. [ex. gain de PSNR par rapport au bicubique vs coût en ms]
2. [ex. effet de FP16 : vitesse vs perte de PSNR]
3. [ex. résolution d'inférence : 128 vs 256]
