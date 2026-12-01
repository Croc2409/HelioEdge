# HelioEdge — Edge-Guided Solar Filament Segmentation

PyTorch implementation and ablation study of **EdgeAttNet** (from-scratch U-Net with an **Edge Prior Module** and **Edge-Guided Multi-Head Self-Attention**) for pixel-precise solar filament segmentation in full-disk H$\alpha$ observations on the **MAGFiLO** dataset.

## Highlights
- **From-Scratch Edge-Guided Attention:** Implements `EdgePriorModule` + two stacked `EGMHSA` layers at the U-Net bottleneck (`Q = x + E'`, `K = x + E'`, `V = x`) with **22.66M** trainable parameters.
- **Leakage-Free Photo-Grouped Splits:** Groups train/val/test splits (`621 / 133 / 133` unique observations → `1,010 / 222 / 207` samples) by underlying photo filename so multi-annotator duplicates never cross splits.
- **Barb-Sensitive Evaluation:** Computes global `IoU`, `Precision`, `Recall`, `Hit/Miss Rate`, `AP@IoU`, and contour-based **Multiscale IoU (MIoU)**, plus validation-only threshold selection.
- **Result:** Outperforms pretrained ResNet34 U-Net baselines (`IoU 0.4865 → 0.5143`, `MIoU 0.7362 → 0.8144`, `AP@0.30 0.8605 → 0.9012`).

## Architecture

![EdgeAttNet Architecture](assets/edgeattnet_architecture.png)

## Qualitative Predictions

![Sample 0](assets/prediction_sample_0.png)
![Sample 1](assets/prediction_sample_1.png)

## Ablation Summary

| Model | IoU | Precision | Recall | Hit Rate | MIoU | AP@0.30 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline ResNet34 U-Net | 0.4865 | 0.6711 | 0.6389 | 0.4977 | 0.7362 | 0.8605 |
| + clDice Loss | 0.4827 | 0.6522 | 0.6500 | 0.4698 | 0.7324 | 0.8837 |
| + Heavy Preprocessing | 0.4822 | 0.6597 | 0.6551 | 0.4698 | 0.7348 | 0.9116 |
| + Sobel Edge Channel | 0.4878 | 0.6622 | 0.6494 | 0.4651 | 0.7410 | 0.8884 |
| EdgeAttNet (from scratch) | 0.5063 | 0.7237 | 0.6276 | 0.5072 | 0.7892 | 0.9029 |
| **EdgeAttNet + Weighted BCE (`pos_weight=3.0`)** | **0.5143** | **0.7007** | **0.6590** | **0.5362** | **0.8144** | **0.9012** |

See [report/Technical_Report.md](report/Technical_Report.md) for the full methodology, architectural details, and failure analysis.

## Repository Structure

```text
HelioEdge/
├── assets/                                         # Qualitative test-set segmentation overlays
├── notebooks/
│   └── edgeattnet_solar_filament_segmentation.ipynb # End-to-end training & evaluation notebook
├── report/
│   └── Technical_Report.md                         # Ablation study & technical report
├── src/
│   ├── dataset.py                                  # MAGFiLODataset & photo-grouped split
│   ├── losses.py                                   # Class-weighted BCEDiceLoss
│   ├── metrics.py                                  # IoU, MIoU, AP@IoU, threshold sweep
│   ├── models.py                                   # EdgePriorModule, EGMHSA, EdgeAttNet
│   └── train.py                                    # Training loop & CLI entrypoint
├── requirements.txt
└── .gitignore
```

## Dataset Setup

1. **MAGFiLO Annotations (`magfilo_2024_v1.0.json`):** Download from the [MAGFiLO Harvard Dataverse repository](https://doi.org/10.7910/DVN/J6JNVK) (*Ahmadzadeh et al., Scientific Data, 2024*, [Paper DOI](https://doi.org/10.1038/s41597-024-03876-y)), containing 10,244 manually annotated solar filaments across 1,593 full-disk GONG H$\alpha$ observations.
2. **Preprocessed H$\alpha$ Images (`processed-H-alpha/`):** Obtain the preprocessed dataset released in the [EdgeAttNet repository](https://github.com/dasjar/EdgeAttNet) (*Solomon et al., 2025*, [arXiv:2509.02964](https://arxiv.org/abs/2509.02964)).
3. Place both under `dataverse_files/`:
   ```text
   dataverse_files/
   ├── magfilo_2024_v1.0.json
   └── processed-H-alpha/
   ```

## Usage

```bash
pip install -r requirements.txt
python -m src.train --json-path dataverse_files/magfilo_2024_v1.0.json --preprocessed-root dataverse_files/processed-H-alpha
```

Or run [notebooks/edgeattnet_solar_filament_segmentation.ipynb](notebooks/edgeattnet_solar_filament_segmentation.ipynb) interactively.
