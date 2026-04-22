"""Train and evaluate baseline and neuro-fuzzy heart disease models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.data import TARGET_COLUMN, download_dataset, load_dataset
from src.feature_engineering import select_top_features
from src.neuro_fuzzy import ANFISClassifier
from src.preprocessing import ANFISPreprocessor, build_baseline_preprocessor, clean_dataframe
from src.visualization import save_eda_plots, save_loss_curve, save_roc_plot


def evaluate(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute classification metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Heart Disease Prediction with Neuro-Fuzzy Model")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--top-k", type=int, default=4, help="Number of selected features for ANFIS")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_path = root / "data" / "raw" / "framingham.csv"
    models_dir = root / "models"
    reports_dir = root / "outputs" / "reports"
    figs_dir = root / "outputs" / "figures"

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    download_dataset(raw_path)
    df = load_dataset(raw_path)
    df = clean_dataframe(df, TARGET_COLUMN)

    save_eda_plots(df, TARGET_COLUMN, figs_dir)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    # Baseline model
    baseline_pre = build_baseline_preprocessor(X_train)
    baseline_model = LogisticRegression(max_iter=2000)
    baseline_pipe = Pipeline(
        steps=[
            ("preprocessor", baseline_pre),
            ("model", baseline_model),
        ]
    )
    baseline_pipe.fit(X_train, y_train)
    baseline_prob = baseline_pipe.predict_proba(X_test)[:, 1]
    baseline_metrics = evaluate(y_test, baseline_prob)

    # Feature engineering for ANFIS on raw space
    numeric_X_train = X_train.select_dtypes(include=[np.number]).copy()
    numeric_X_test = X_test.select_dtypes(include=[np.number]).copy()

    selected_features, ranking = select_top_features(
        numeric_X_train.fillna(numeric_X_train.median()),
        pd.Series(y_train),
        top_k=args.top_k,
        random_state=args.random_state,
    )

    anfis_pre = ANFISPreprocessor(feature_names=selected_features).fit(numeric_X_train)
    X_train_anfis = anfis_pre.transform(numeric_X_train)
    X_test_anfis = anfis_pre.transform(numeric_X_test)

    anfis = ANFISClassifier(n_features=X_train_anfis.shape[1], n_mfs=2, seed=args.random_state)
    loss_history = anfis.fit(X_train_anfis, y_train, epochs=args.epochs, lr=args.lr)

    anfis_prob = anfis.predict_proba(X_test_anfis)
    anfis_metrics = evaluate(y_test, anfis_prob)

    # Interpretability artifacts
    rules = anfis.explain_rules(selected_features)
    example_reasoning = []
    for i in range(min(3, len(X_test_anfis))):
        explanation = anfis.explain_prediction(X_test_anfis[i], selected_features, top_n_rules=3)
        example_reasoning.append(
            {
                "sample_index": int(i),
                "true_label": int(y_test[i]),
                "reasoning": explanation,
            }
        )

    # Save artifacts
    joblib.dump(baseline_pipe, models_dir / "baseline_logistic.joblib")
    joblib.dump(anfis_pre, models_dir / "anfis_preprocessor.joblib")
    torch_path = models_dir / "anfis_model.pt"
    import torch

    torch.save(
        {
            "state_dict": anfis.state_dict(),
            "n_features": anfis.n_features,
            "n_mfs": anfis.n_mfs,
        },
        torch_path,
    )

    ranking.to_csv(reports_dir / "feature_ranking.csv", index=False)

    with open(reports_dir / "fuzzy_rules.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rules))

    with open(reports_dir / "prediction_reasoning_examples.json", "w", encoding="utf-8") as f:
        json.dump(example_reasoning, f, indent=2)

    metrics = {"baseline_logistic_regression": baseline_metrics, "neuro_fuzzy_anfis": anfis_metrics}
    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(models_dir / "anfis_metadata.json", "w", encoding="utf-8") as f:
        json.dump({"selected_features": selected_features}, f, indent=2)

    save_roc_plot(y_test, baseline_prob, anfis_prob, figs_dir / "roc_curve.png")
    save_loss_curve(loss_history, figs_dir / "anfis_training_loss.png")

    print("Training complete.")
    print("Selected ANFIS features:", selected_features)
    print("Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
