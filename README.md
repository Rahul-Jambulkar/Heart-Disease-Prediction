# Heart Disease Prediction with Neuro-Fuzzy Learning (ANFIS-like)

This project implements a complete **end-to-end heart disease prediction system** using a custom **Neuro-Fuzzy model (ANFIS-like first-order Sugeno system)** and compares it with a baseline Logistic Regression model.

## 1) Dataset

- Dataset: **Framingham Heart Study** (public dataset mirrored from open repositories / Kaggle community usage).
- Target: `TenYearCHD` (10-year risk of coronary heart disease).
- Auto-download is included in code (`src/data.py`).
- If download fails, place CSV manually at: `data/raw/framingham.csv`.

## 2) Project Structure

```text
Heart-Disease-Prediction/
├── app/
│   └── app.py
├── data/
│   ├── processed/
│   └── raw/
├── models/
├── notebooks/
│   └── README.md
├── outputs/
│   ├── figures/
│   └── reports/
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── feature_engineering.py
│   ├── neuro_fuzzy.py
│   ├── preprocessing.py
│   ├── train.py
│   └── visualization.py
└── requirements.txt
```

## 3) Neuro-Fuzzy Model Design

- **Model type:** Custom ANFIS-like classifier (first-order Sugeno).
- **Membership functions:** Gaussian per selected input feature.
- **Rules:** Cartesian product of MF indices (with 2 MFs per feature → interpretable rule set).
- **Inference:**
  1. Compute membership degrees.
  2. Compute rule firing strengths (product T-norm).
  3. Normalize firing strengths.
  4. Compute linear consequent output per rule.
  5. Aggregate weighted sum to final logit; sigmoid gives probability.
- **Neural learning:** Premise parameters (centers/sigmas) and consequent parameters are updated jointly using gradient-based learning (Adam + BCEWithLogitsLoss in PyTorch).

## 4) Preprocessing & Feature Engineering

- Duplicate removal and target consistency checks.
- Missing value handling:
  - Numeric: median imputation.
  - Categorical: mode imputation (baseline pipeline supports this).
- Outlier handling: quantile clipping (1st–99th percentile).
- Encoding: OneHotEncoder for categorical features (baseline path).
- Scaling: StandardScaler.
- Feature selection for ANFIS: combined score from **Mutual Information + Random Forest importance**.

## 5) Metrics & Visualizations

The training script produces:

- Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC (`outputs/reports/metrics.json`)
- Feature ranking (`outputs/reports/feature_ranking.csv`)
- Fuzzy rules (`outputs/reports/fuzzy_rules.txt`)
- Human-readable prediction reasoning examples (`outputs/reports/prediction_reasoning_examples.json`)
- Plots:
  - Feature distributions
  - Correlation heatmap
  - ANFIS training loss
  - ROC comparison curve

## 6) Setup (Step-by-Step)

### A. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
pip install --upgrade pip
pip install -r requirements.txt
```

Recommended Python: **3.10+**

### B. Train models

```bash
python -m src.train --epochs 80 --lr 0.01 --top-k 4
```

Expected outputs:
- Downloaded dataset at `data/raw/framingham.csv`
- Saved models in `models/`
- Reports in `outputs/reports/`
- Figures in `outputs/figures/`

### C. Run app

```bash
streamlit run app/app.py
```

Then open the local Streamlit URL, enter feature values, and click **Predict**.

## 7) Example Console Output (training)

```text
Training complete.
Selected ANFIS features: ['age', 'sysBP', 'glucose', 'totChol']
Metrics:
{
  "baseline_logistic_regression": {
    "accuracy": 0.85,
    "precision": 0.62,
    "recall": 0.28,
    "f1_score": 0.39,
    "roc_auc": 0.74
  },
  "neuro_fuzzy_anfis": {
    "accuracy": 0.84,
    "precision": 0.58,
    "recall": 0.30,
    "f1_score": 0.40,
    "roc_auc": 0.73
  }
}
```

(Values vary across runs/splits.)

## 8) Notes

- This implementation intentionally preserves interpretability via explicit fuzzy rules.
- You can tune `--epochs`, `--lr`, and `--top-k` to trade off performance vs. rule complexity.
