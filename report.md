# Rapport : Super-résolution ×2 (ESPCN, DIV2K)

**Données et prétraitement.** DIV2K : les 800 images HR d'entraînement servent à l'entraînement ;
les 100 images de validation officielles sont coupées en 50 val / 50 test. Les images basse
résolution (LR) sont créées en réduisant les HR ×2 en bicubique (PIL), après recadrage des
dimensions HR à un multiple de 2. Entraînement sur des patchs aléatoires alignés (HR 256×256 /
LR 128×128, 8 patchs par image chargée), avec flips horizontal et vertical. Tenseurs dans [0,1],
format (B,C,H,W).

**Modèle et loss.** ESPCN-x2 : conv 5×5 (64) → conv 3×3 (32) → conv 3×3 (12) → PixelShuffle ×2,
activations tanh, plus une branche résiduelle (upsampling bilinéaire de l'entrée) : le réseau
n'apprend que la correction à apporter. **26 800 paramètres**, fichier ONNX de 106 Ko.
Loss L1, Adam (lr 1e-3, décroissance cosinus), 60 epochs, batch de 32 patchs. Entraînement sur
RTX 5060 : environ 25 s par epoch, soit environ 30 min. La courbe se stabilise vers l'epoch 45.

**Résultats (test, 50 images ; PSNR/SSIM sur le canal Y, bord de 2 px ignoré).**

| Méthode | PSNR (dB) | SSIM |
|---|---|---|
| Bicubique | 32,51 | 0,904 |
| ESPCN-x2 FP32 | **34,13** (+1,61) | **0,928** |
| ESPCN-x2 FP16 | 34,13 | 0,928 |

Meilleur PSNR en validation : 34,76 dB (bicubique 32,83 dB). Exemples qualitatifs (LR | bicubique |
SR | HR) : `src/runs/espcn_x2/samples/`.

**Vitesse (LR 256×256 → SR 512×512, 1 image, après échauffement).**

| Configuration | Temps | FPS (modèle seul) |
|---|---|---|
| PC, RTX 5060, PyTorch FP32 | 1,49 ms | 673 |
| PC, RTX 5060, PyTorch FP16 | 0,91 ms | 1094 |
| PC, CPU, ONNX Runtime | 11,93 ms | 84 |
| Jetson [modèle], PyTorch FP32, size 256 | [XX] ms | [XX] |
| Jetson, PyTorch FP16, size 256 | [XX] ms | [XX] |
| Jetson, PyTorch FP16, size 128 | [XX] ms | [XX] |

**Bonus : comparaison de modèles et facteur ×4 (test, 50 images ; vitesse RTX 5060).**

| Modèle | Paramètres | PSNR (dB) | Gain vs bicubique | SSIM | FP32 | FP16 |
|---|---|---|---|---|---|---|
| ESPCN ×2 | 26 800 | **34,13** | **+1,61** | **0,928** | **1,49 ms** | **0,91 ms** |
| FSRCNN ×2 | 24 700 | 33,02 | +0,51 | 0,916 | 2,66 ms | 2,56 ms |
| ESPCN ×4 (LR 128 → 512) | 37 200 | 29,05 | +0,87 | 0,797 | 0,69 ms | 0,70 ms |

À taille égale, ESPCN bat FSRCNN en précision et en vitesse. FSRCNN, sans branche résiduelle,
converge plus lentement et de façon plus instable (24,6 dB à l'epoch 1, validation irrégulière).
Sa déconvolution finale est aussi plus coûteuse que le PixelShuffle. En ×4, le gain est plus faible
qu'en ×2 (16 fois moins de pixels en entrée), mais la démo est visuellement plus parlante.

**Jetson et démo.** Caméra IMX219 (pipeline GStreamer `nvarguscamerasrc`). Chaque image est
recadrée au carré, réduite à [size]×[size] (entrée LR), puis passée au modèle. À gauche : l'entrée
LR agrandie au plus proche voisin, à droite : la sortie SR ×2, avec les FPS et le temps d'inférence
en surimpression. FPS mesurés sur Jetson : [XX]. La démo a d'abord été validée sur PC
(téléphone en webcam) : environ 2 ms d'inférence pour une entrée de 256×256, limitée par la caméra
à 60 FPS. Un mode « rideau » (`--wipe`) montre la même zone avec l'entrée LR à gauche de la
ligne et la sortie SR à droite : la pixelisation du texte disparaît du côté SR.

![Démo en mode rideau : LR à gauche, SR ×2 à droite](src/runs/espcn_x2/demo_rideau.png)

**Leçons précision / vitesse.**
1. **Un modèle minuscule suffit pour un vrai gain.** Avec 26 800 paramètres, ESPCN gagne +1,6 dB
   par rapport au bicubique tout en restant largement temps réel. Les modèles de l'état de l'art
   gagnent davantage, mais avec des millions de paramètres, ce qui est incompatible avec le temps
   réel sur une carte embarquée.
2. **Le FP16 est sans perte, mais son gain dépend de la charge.** Pour ESPCN ×2 en 256, il
   accélère l'inférence de 1,6× sans aucune perte de PSNR (34,125 contre 34,126 dB). Pour les
   calculs plus petits (FSRCNN, ESPCN ×4 en 128), il n'apporte presque rien : le coût de lancement
   des opérations GPU domine.
3. **L'architecture compte plus que le nombre de paramètres.** FSRCNN et ESPCN ont presque la même
   taille, mais ESPCN est plus précis (+1,1 dB) et presque 2× plus rapide grâce au PixelShuffle et à
   la branche résiduelle.
4. **Optimiser le PSNR donne des images fidèles mais un peu douces.** La loss L1 pousse le modèle à
   « moyenner » les détails incertains. Une netteté perçue plus forte demanderait une loss
   perceptuelle ou un GAN, incompatibles avec le budget de calcul embarqué.
5. **Le matériel compte plus que le format.** Le même modèle passe de 84 FPS (CPU, ONNX) à plus
   de 1000 FPS (GPU, FP16). Sur Jetson, réduire la résolution d'inférence (128 au lieu de 256)
   est le levier restant si les FPS sont insuffisants : 4× moins de pixels à traiter. [à confirmer
   avec les mesures Jetson]
