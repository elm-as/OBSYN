"""Design matrices and the two classifiers compared in OBSYN."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.obsyn_config import BODY_COLUMNS, TARGET, ModelConfig

MODEL_NAMES: tuple[str, ...] = ("logistic", "lightgbm")


def build_design_matrix(rows: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """One-hot encoded predictors; 'habits' removes height and weight (and therefore BMI)."""
    drop = [TARGET, "is_real", "bmi"] + (list(BODY_COLUMNS) if feature_set == "habits" else [])
    frame = pd.get_dummies(rows.drop(columns=drop), drop_first=False, dtype=float)
    return frame.astype(float)


def fit_classifier(name: str, data: tuple[np.ndarray, np.ndarray], config: ModelConfig):
    """Fit one of the two models on (features, labels) numpy arrays."""
    features, labels = data
    if name == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=config.logistic_c, max_iter=3000))
    else:
        model = lgb.LGBMClassifier(n_estimators=config.n_estimators, learning_rate=config.learning_rate,
                                   num_leaves=config.num_leaves, min_child_samples=config.min_child_samples,
                                   random_state=config.random_state, verbose=-1)
    return model.fit(features, labels)


def fit_detector(features: np.ndarray, is_real: np.ndarray, config: ModelConfig):
    """LightGBM that tries to tell real answers from synthetic rows."""
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                               random_state=config.random_state, verbose=-1)
    return model.fit(features, is_real)
