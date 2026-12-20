"""Tests for OBSYN: the real-answer flag, the BMI audit, design matrices and the detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.obsyn_config import CLASS_ORDER, ModelConfig
from src.ingestion.survey_loader import bmi_class, flag_real_answers, load_survey_records
from src.modeling.obesity_models import build_design_matrix

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


@pytest.fixture(scope="module")
def records():
    return load_survey_records(RAW_DIR)


def test_real_flag_rejects_fractional_answers() -> None:
    rows = pd.DataFrame({"FCVC": [2.0, 2.4], "NCP": [3.0, 3.0], "CH2O": [2.0, 2.0], "FAF": [1.0, 1.0],
                         "TUE": [0.0, 0.0], "Age": [21.0, 21.0]})
    assert flag_real_answers(rows).tolist() == [True, False]


def test_about_a_quarter_of_rows_are_real(records) -> None:
    # Les auteurs indiquent 23 % de réponses réelles et 77 % de lignes générées par SMOTE.
    assert 0.20 < records.audit["real_share"] < 0.27


def test_bmi_class_uses_author_thresholds() -> None:
    rows = pd.DataFrame({"Height": [1.70] * 3, "Weight": [50.0, 65.0, 120.0]})
    assert bmi_class(rows).tolist() == ["Insufficient_Weight", "Normal_Weight", "Obesity_Type_III"]


def test_labels_mostly_follow_bmi(records) -> None:
    assert records.audit["label_matches_bmi_real"] > 0.9


def test_habits_matrix_has_no_body_measures(records) -> None:
    columns = build_design_matrix(records.rows, "habits").columns
    assert "Height" not in columns and "Weight" not in columns and "bmi" not in columns


def test_class_mix_covers_every_class(records) -> None:
    assert records.class_mix_df["class"].tolist() == list(CLASS_ORDER)
    assert int(records.class_mix_df[["real", "synthetic"]].to_numpy().sum()) == records.audit["rows"]
