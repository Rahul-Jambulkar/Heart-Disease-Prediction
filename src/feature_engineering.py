"""Feature engineering and selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif


def select_top_features(
    X: pd.DataFrame,
    y: pd.Series,
    top_k: int = 4,
    random_state: int = 42,
) -> tuple[list[str], pd.DataFrame]:
    """Select top features by averaging MI and random forest importance rankings."""
    mi = mutual_info_classif(X, y, random_state=random_state)
    rf = RandomForestClassifier(n_estimators=300, random_state=random_state)
    rf.fit(X, y)
    rf_imp = rf.feature_importances_

    mi_norm = (mi - mi.min()) / (mi.max() - mi.min() + 1e-12)
    rf_norm = (rf_imp - rf_imp.min()) / (rf_imp.max() - rf_imp.min() + 1e-12)
    score = 0.5 * mi_norm + 0.5 * rf_norm

    ranking = pd.DataFrame(
        {
            "feature": X.columns,
            "mutual_info": mi,
            "rf_importance": rf_imp,
            "combined_score": score,
        }
    ).sort_values("combined_score", ascending=False)

    selected = ranking.head(top_k)["feature"].tolist()
    return selected, ranking
