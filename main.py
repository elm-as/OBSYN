"""End-to-end CLI for OBSYN: find the real answers, then measure every model on them."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from src.core.obsyn_config import ObsynPipelineConfig
from src.evaluation.obesity_evaluation import build_obsyn_evaluation_report
from src.ingestion.survey_loader import load_survey_records
from src.visualization.obsyn_static_figures import FIGURE_FILES, render_obsyn_figures


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows."""
    return json.loads(table.to_json(orient="records"))


def execute_obsyn_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = ObsynPipelineConfig.create_default(root_dir)
    records = load_survey_records(config.paths.raw_dir)
    report = build_obsyn_evaluation_report(records.rows, config.model)
    scores = report.scheme_df.set_index(["scheme", "feature_set", "model"])["accuracy"]
    results = {
        "audit": records.audit,
        "class_mix": _records(records.class_mix_df),
        "kpis": {"habits_lightgbm_random_all": float(scores["random_all_rows", "habits", "lightgbm"]),
                 "habits_lightgbm_real_only": float(scores["real_only", "habits", "lightgbm"]),
                 "habits_best_real_only": float(scores.xs(("real_only", "habits")).max()),
                 "all_lightgbm_random_all": float(scores["random_all_rows", "all", "lightgbm"]),
                 "real_majority_class_share": records.audit["real_majority_class_share"],
                 "synthetic_detector_auc_after_rounding": report.detect_auc},
        "schemes": _records(report.scheme_df),
        "real_confusion_habits_lightgbm": json.loads(report.real_confusion_df.to_json(orient="index")),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    extras = {"majority": records.audit["real_majority_class_share"], "class_mix": records.class_mix_df}
    render_obsyn_figures(report, extras, config.paths.images_dir)
    return results


if __name__ == "__main__":
    output = execute_obsyn_pipeline(Path(__file__).parent)
    print(json.dumps(output["kpis"], indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
