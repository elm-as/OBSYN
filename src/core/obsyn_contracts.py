"""Contracts and exceptions for OBSYN."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class ObsynDataError(ValueError):
    """Raised when the raw file is missing or malformed."""


@dataclass(frozen=True)
class SurveyRecords:
    """All rows with the real-response flag and BMI, plus the audit tables."""

    rows: pd.DataFrame
    audit: dict
    class_mix_df: pd.DataFrame


@dataclass(frozen=True)
class ObsynEvaluationReport:
    """Scores per validation scheme, feature set and model, plus the real-versus-synthetic probe."""

    scheme_df: pd.DataFrame
    detect_auc: float
    real_confusion_df: pd.DataFrame
