"""Streamlit app for neuro-fuzzy heart disease prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import torch

from src.neuro_fuzzy import ANFISClassifier


@st.cache_resource
def load_artifacts():
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"

    with open(models_dir / "anfis_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    preprocessor = joblib.load(models_dir / "anfis_preprocessor.joblib")
    checkpoint = torch.load(models_dir / "anfis_model.pt", map_location="cpu")

    model = ANFISClassifier(n_features=checkpoint["n_features"], n_mfs=checkpoint["n_mfs"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return meta["selected_features"], preprocessor, model


def main():
    st.set_page_config(page_title="Heart Disease Neuro-Fuzzy Predictor", layout="centered")
    st.title("❤️ Heart Disease Prediction (Neuro-Fuzzy)")
    st.write("Enter patient values for ANFIS-selected features.")

    try:
        selected_features, preprocessor, model = load_artifacts()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load model artifacts: {exc}")
        st.info("Run training first: `python -m src.train`")
        return

    inputs = {}
    for feat in selected_features:
        inputs[feat] = st.number_input(feat, value=0.0, step=0.1)

    if st.button("Predict"):
        import pandas as pd

        row = pd.DataFrame([inputs])
        X = preprocessor.transform(row)
        with torch.no_grad():
            prob = float(model.predict_proba(X)[0])
        st.metric("Predicted Risk Probability", f"{prob:.3f}")
        st.write("Risk class:", "High Risk" if prob >= 0.5 else "Low Risk")

        reasoning = model.explain_prediction(np.asarray(X[0]), selected_features, top_n_rules=3)
        st.text_area("Human-readable rule reasoning", reasoning, height=220)


if __name__ == "__main__":
    main()
