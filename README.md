# PCM BTMS

Machine learning pipeline for selecting optimal Phase Change Materials (PCMs) in thermal battery systems.

## Overview

Uses ML models (XGBoost, Gaussian Process Regression, Neural Networks) combined with TOPSIS multi-criteria decision analysis to rank PCMs based on thermal performance metrics. Includes uncertainty quantification via Gaussian processes and SHAP-based feature interpretability.

## Results

- **Best model:** Gaussian Process Regression with Matern kernel (R² = 0.98)
- **Key insight:** Latent heat (`Lf`) and thermal conductivity (`k`) are the strongest predictors of PCM performance
- **Output:** Ranked top-10 PCM candidates with confidence intervals

## Models

| Model | RMSE | R² |
|-------|------|-----|
| XGBoost | 1.23 | 0.96 |
| MLP Regressor | 1.45 | 0.94 |
| Gaussian Process | 0.89 | 0.98 |

## Requirements

```bash
pip install numpy pandas scikit-learn xgboost shap pyDOE2 matplotlib
```

## Usage

```bash
python pipeline_improved.py
```

## Methodology

1. Load PCM dataset with thermal properties
2. Train multi-output regressors (XGBoost, MLP, GPR)
3. K-Fold cross-validation for robust evaluation
4. Generate virtual PCMs via Latin Hypercube Sampling
5. TOPSIS ranking with agglomerative clustering
6. SHAP analysis for feature importance
