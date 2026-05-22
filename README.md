# Multi-Model Agricultural Intelligence System

## Overview
This repository implements an integrated decision support system for precision agriculture. It combines:
- Decision Tree classification for crop recommendation
- KNN-based clustering for soil profile segmentation
- Linear Regression for crop yield prediction

## Architecture
```mermaid
flowchart LR
  A[Data Sources] --> B[Preprocessing]
  B --> C1[Decision Tree: Crop Recommendation]
  B --> C2[KNN Graph Clustering: Soil Segments]
  B --> C3[Linear Regression: Yield Prediction]
  C1 --> D[Model Serialization]
  C2 --> D
  C3 --> D
  D --> E[Unified Tkinter GUI]
  E --> F[Outputs + Plots]
```

## Data
Two public agricultural datasets are used to satisfy the three modeling tasks:
- Crop Recommendation Dataset (classification and clustering)
- Crop Yield Prediction Dataset (regression)

See data/README.md for download links, column definitions, and preprocessing rationale.

## Setup
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train Models and Generate Artifacts
```bash
python -m src.models
```
This produces serialized models in models/ and evaluation plots in results/.

## Run the GUI
```bash
python -m src.gui
```

## Quantitative Performance Summary
After training, metrics are written to results/metrics.json and can be summarized here.

| Model | Metrics |
| --- | --- |
| Decision Tree | Accuracy, Precision (macro), Recall (macro) |
| KNN Clustering | Silhouette score |
| Linear Regression | RMSE, MAE, R2 |

## Outputs
Expected artifacts in results/:
- feature_importance.png
- cluster_scatter.png
- residuals.png
- metrics.json

## Future Work
- Integrate live IoT sensor streams for dynamic feature updates and online inference.
- Add remote sensing features (satellite imagery indices) and compare with ensemble models.

## License
MIT. See LICENSE.
