"""Four validation schemes, two feature sets, two models, and a real-versus-synthetic probe."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.core.obsyn_config import CLASS_ORDER, FEATURE_SETS, N_FOLDS, ORDINAL_ANSWERS, TARGET, ModelConfig
from src.core.obsyn_contracts import ObsynEvaluationReport
from src.modeling.obesity_models import MODEL_NAMES, build_design_matrix, fit_classifier, fit_detector

SCHEMES: dict[str, str] = {
    "random_all_rows": "Random 5-fold on all rows (as usually published)",
    "random_scored_on_real": "Same predictions, scored on real rows only",
    "real_test_synthetic_in_train": "Real rows held out, synthetic rows in training",
    "real_only": "Real rows only, 5-fold",
}


def _folds(labels: np.ndarray, seed: int) -> StratifiedKFold:
    """Stratified folds; tiny classes fall back to plain splitting inside scikit-learn's warning."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)


def _oof(x: np.ndarray, y: np.ndarray, ctx: dict) -> np.ndarray:
    """Out-of-fold predictions on (x, y); ctx carries the model name, config and optional extra training rows."""
    pred = np.empty(len(y), dtype=object)
    extra_x, extra_y = ctx.get("extra", (np.empty((0, x.shape[1])), np.empty(0, dtype=object)))
    for train, test in _folds(y, ctx["config"].random_state).split(x, y):
        data = (np.vstack([x[train], extra_x]), np.concatenate([y[train], extra_y]))
        model = fit_classifier(ctx["model"], data, ctx["config"])
        pred[test] = model.predict(x[test])
    return pred


def _score(rows: list, key: tuple, truth_pred: tuple) -> None:
    """Append accuracy and macro F1 for one (scheme, feature set, model)."""
    truth, pred = truth_pred
    rows.append({"scheme": key[0], "feature_set": key[1], "model": key[2], "n_scored": len(truth),
                 "accuracy": accuracy_score(truth, pred), "macro_f1": f1_score(truth, pred, average="macro")})


def _schemes_for(rows: pd.DataFrame, feature_set: str, config: ModelConfig) -> tuple[list, dict]:
    """All schemes for one feature set; also returns real-row predictions of the real-only LightGBM."""
    x = build_design_matrix(rows, feature_set).to_numpy()
    y = rows[TARGET].to_numpy(dtype=object)
    real = rows["is_real"].to_numpy()
    out, kept = [], {}
    for name in MODEL_NAMES:
        ctx = {"model": name, "config": config}
        pred_all = _oof(x, y, ctx)
        _score(out, ("random_all_rows", feature_set, name), (y, pred_all))
        _score(out, ("random_scored_on_real", feature_set, name), (y[real], pred_all[real]))
        pred_mixed = _oof(x[real], y[real], {**ctx, "extra": (x[~real], y[~real])})
        _score(out, ("real_test_synthetic_in_train", feature_set, name), (y[real], pred_mixed))
        pred_real = _oof(x[real], y[real], ctx)
        _score(out, ("real_only", feature_set, name), (y[real], pred_real))
        kept[name] = pred_real
    return out, kept


def detect_synthetic_auc(rows: pd.DataFrame, config: ModelConfig) -> float:
    """Cross-validated AUC of telling real from synthetic once every answer and the age are rounded.

    Rounding removes the trivial clue (fractional values), so the AUC measures whether synthetic
    rows also differ in their joint distribution.
    """
    rounded = rows.copy()
    for col in list(ORDINAL_ANSWERS) + ["Age"]:
        rounded[col] = rounded[col].round()
    rounded["Height"] = rounded["Height"].round(2)
    rounded["Weight"] = rounded["Weight"].round()
    x = build_design_matrix(rounded, "all").to_numpy()
    y = rows["is_real"].to_numpy().astype(int)
    scores = np.zeros(len(y))
    for train, test in StratifiedKFold(N_FOLDS, shuffle=True, random_state=config.random_state).split(x, y):
        scores[test] = fit_detector(x[train], y[train], config).predict_proba(x[test])[:, 1]
    return float(roc_auc_score(y, scores))


def build_obsyn_evaluation_report(rows: pd.DataFrame, config: ModelConfig) -> ObsynEvaluationReport:
    """Run every scheme for both feature sets, the detector, and the confusion of the honest model."""
    records, honest = [], {}
    for feature_set in FEATURE_SETS:
        scored, kept = _schemes_for(rows, feature_set, config)
        records += scored
        honest[feature_set] = kept
    truth = rows.loc[rows["is_real"], TARGET]
    confusion = pd.crosstab(truth.to_numpy(), honest["habits"]["lightgbm"], rownames=["true"], colnames=["predicted"])
    confusion = confusion.reindex(index=list(CLASS_ORDER), columns=list(CLASS_ORDER), fill_value=0).fillna(0).astype(int)
    return ObsynEvaluationReport(scheme_df=pd.DataFrame(records), detect_auc=detect_synthetic_auc(rows, config),
                                 real_confusion_df=confusion)
