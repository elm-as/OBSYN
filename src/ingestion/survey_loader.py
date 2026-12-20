"""Load the obesity survey, flag the rows that are real answers, and audit labels against BMI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.core.obsyn_config import BMI_EDGES, CLASS_ORDER, ORDINAL_ANSWERS, RAW_FILE, TARGET
from src.core.obsyn_contracts import ObsynDataError, SurveyRecords


def flag_real_answers(rows: pd.DataFrame) -> pd.Series:
    """True when every questionnaire answer and the age are whole numbers.

    The survey only offered whole answers; SMOTE interpolates between neighbours and almost always
    produces fractional values, so fractional rows are synthetic.
    """
    answers = rows[list(ORDINAL_ANSWERS) + ["Age"]]
    return answers.apply(lambda col: np.isclose(col, col.round())).all(axis=1)


def bmi_class(rows: pd.DataFrame) -> pd.Series:
    """Class implied by the body-mass index with the authors' thresholds."""
    bmi = rows["Weight"] / rows["Height"] ** 2
    return pd.cut(bmi, bins=list(BMI_EDGES), labels=list(CLASS_ORDER), right=False).astype(str)


def load_survey_records(raw_dir: Path) -> SurveyRecords:
    """Read the file, add the real flag and BMI, and build the audit."""
    path = raw_dir / RAW_FILE
    if not path.is_file():
        raise ObsynDataError(f"Missing {path}")
    rows = pd.read_csv(path)
    rows["is_real"] = flag_real_answers(rows)
    rows["bmi"] = rows["Weight"] / rows["Height"] ** 2
    agrees = bmi_class(rows) == rows[TARGET]
    mix = pd.crosstab(rows[TARGET], rows["is_real"]).reindex(list(CLASS_ORDER))
    mix.columns = ["synthetic", "real"]
    audit = {"rows": len(rows), "real_rows": int(rows["is_real"].sum()), "real_share": float(rows["is_real"].mean()),
             "duplicate_rows": int(rows.drop(columns=["is_real", "bmi"]).duplicated().sum()),
             "label_matches_bmi_real": float(agrees[rows["is_real"]].mean()),
             "label_matches_bmi_synthetic": float(agrees[~rows["is_real"]].mean()),
             "real_majority_class_share": float(rows.loc[rows["is_real"], TARGET].value_counts(normalize=True).iloc[0])}
    return SurveyRecords(rows=rows, audit=audit, class_mix_df=mix.reset_index().rename(columns={TARGET: "class"}))
