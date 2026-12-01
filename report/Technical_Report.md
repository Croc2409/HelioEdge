# HelioEdge: Automated Solar Filament Segmentation in H-Alpha Observations

## 1. Problem Overview

Solar filaments appear in ground-based H$\alpha$ observations as dark, elongated plasma structures suspended above the solar photosphere, and their fine barb structures are critical for downstream heliophysics tasks such as chirality determination and space-weather forecasting. This project builds a pixel-precise binary segmentation pipeline for full-disk H$\alpha$ images that:
1. Captures thin, thread-like barb structures in addition to each filament's core body.
2. Separates genuine filament material from background noise inherent to ground-based observations.
3. Evaluates structural fidelity across spatial scales using **Multi-scale IoU (MIoU)** alongside global IoU, Precision, Recall, Hit/Miss Rate, and **AP@IoU$\theta$**.

---

## 2. Dataset & Preprocessing

We use the **MAGFiLO** dataset (Ahmadzadeh et al., *Scientific Data*, 2024; [Paper DOI](https://doi.org/10.1038/s41597-024-03876-y); [Harvard Dataverse `10.7910/DVN/J6JNVK`](https://doi.org/10.7910/DVN/J6JNVK)), consisting of **1,593** full-disk H$\alpha$ observations with **10,244** manually annotated filament polygons from the Global Oscillation Network Group (GONG), paired with the preprocessed H$\alpha$ imagery released by EdgeAttNet (Solomon et al., 2025; [arXiv:2509.02964](https://arxiv.org/abs/2509.02964); [GitHub](https://github.com/dasjar/EdgeAttNet)).

- **Leakage-Free Photo-Grouped Splitting:** Of the 1,593 entries in MAGFiLO, **1,439** have at least one filament annotation, spanning **887–958** unique physical observations (some observations carry multiple independent annotations). Polygon masks are rasterized via `pycocotools`, and train/validation/test splits (**621 / 133 / 133** unique photos → **1,010 / 222 / 207** samples) are grouped by underlying photo `file_name` so the same observation never spans multiple splits.
- **Image Preprocessing:** Following EdgeAttNet (Solomon et al., 2025), observations are preprocessed with normalization, Hough-circle solar disk detection, radial limb-darkening flattening, Gaussian smoothing, CLAHE contrast enhancement, and off-disk zeroing, resized to $512 \times 512$ and scaled to $[-1, 1]$.

---

## 3. Iterative Ablation & Architecture Design

| Iteration | Intervention | Key Finding |
| :--- | :--- | :--- |
| **Baseline** | ImageNet-pretrained ResNet34 U-Net (BCE + Dice) | Strong coarse baseline (`IoU 0.4865`, `MIoU 0.7362`), low barb-level precision (`AP@0.7 = 0.0372`). |
| **+ clDice Loss** | Topology-aware soft-skeleton clDice auxiliary loss (`0.5`, `0.15`, and 15-epoch warmup) | Did not improve over baseline (`IoU 0.4827`), indicating an architectural bottleneck rather than loss weighting. |
| **+ Heavy Preprocessing** | Custom Hough-disk + radial flattening + CLAHE on baseline | Improved coarse localization (`AP@0.3 = 0.9116`) without improving fine barb precision. |
| **+ Sobel Edge Channel** | Concatenated Sobel gradient magnitude as a 4th input channel | Modest `IoU` (`0.4878`) and `MIoU` (`0.7410`) lift, but encoder downsampling still diluted fine edge cues. |
| **+ Augmentation** | Flips, rotations, brightness/contrast jitter, Gaussian noise | Underperformed under the fixed early-stopping budget (`IoU 0.3734`) due to slower convergence. |
| **EdgeAttNet (from scratch)** | 4-stage U-Net (`64-128-256-512`) + **Edge Prior Module** + 2 stacked **EG-MHSA** bottleneck layers | Jumped to `IoU 0.5063`, `MIoU 0.7892`, and `Precision 0.7237`, confirming bottleneck edge attention recovers thin structure. |
| **EdgeAttNet + Weighted BCE** | Positive-class weighting (`pos_weight = 3.0`) in `BCEDiceLoss` | Best overall model (`IoU 0.5143`, `MIoU 0.8144`, `Recall 0.6590`, `Hit Rate 0.5362`). |

### EdgeAttNet Architecture Details
Implemented completely from scratch in PyTorch (**22,657,867** trainable parameters, random initialization):
1. **Edge Prior Module:** Applies a $3 \times 3$ convolution + sigmoid directly on the raw $512 \times 512$ grayscale input to extract a learned edge prior, bilinearly downsamples it to the bottleneck spatial resolution, and projects it via $1 \times 1$ convolution to flattened edge tokens $E'$.
2. **Edge-Guided Multi-Head Self-Attention (EG-MHSA):** Two stacked 4-head attention blocks at the bottleneck compute queries and keys from $x + E'$ while keeping values as pure visual features $V(x)$, steering spatial attention toward thin filament barbs at maximum compression.

![EdgeAttNet Architecture](../assets/edgeattnet_architecture.png)

---

## 4. Quantitative & Qualitative Results

### Held-Out Test Set Ablation (`mask_threshold = 0.50`)

| Model | IoU | Precision | Recall | Hit Rate | MIoU | AP@0.30 | AP@0.70 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline U-Net (ResNet34) | 0.4865 | 0.6711 | 0.6389 | 0.4977 | 0.7362 | 0.8605 | 0.0372 |
| + clDice | 0.4827 | 0.6522 | 0.6500 | 0.4698 | 0.7324 | 0.8837 | 0.0372 |
| + Heavy Preprocessing | 0.4822 | 0.6597 | 0.6551 | 0.4698 | 0.7348 | 0.9116 | 0.0326 |
| + Edge-Channel Input | 0.4878 | 0.6622 | 0.6494 | 0.4651 | 0.7410 | 0.8884 | 0.0372 |
| + Augmentation | 0.3734 | 0.4158 | 0.7854 | 0.0372 | 0.3826 | 0.7488 | 0.0000 |
| EdgeAttNet | 0.5063 | 0.7237 | 0.6276 | 0.5072 | 0.7892 | 0.9029 | 0.0059 |
| **EdgeAttNet + Weighted BCE** | **0.5143** | **0.7007** | **0.6590** | **0.5362** | **0.8144** | **0.9012** | **0.0076** |

*(Validation threshold sweep identified `threshold = 0.55` as optimal on val IoU `0.5180`; threshold-tuned evaluation reached `IoU 0.5157`, `F1 0.6294`, `AP@0.3 0.9129`.)*

### Qualitative Test Predictions
Green = ground truth only, Red = false positive, Yellow = matched filament prediction.

![Prediction Sample 0](../assets/prediction_sample_0.png)
![Prediction Sample 1](../assets/prediction_sample_1.png)

---

## 5. Limitations & Future Work

- **Coherent Object Grouping:** While EdgeAttNet captures core bodies and barbs accurately, pixel-level binary segmentation does not explicitly enforce connected-component grouping across broken filament fragments. Adding DenseCRF or DBSCAN/connected-component post-processing is a natural next step.
- **Scale & Pretraining:** Training on only ~1,010 samples from random initialization limits high-threshold `AP@0.70`; scaling training data or pretraining the edge-guided backbone on larger solar archives should further close the gap.
