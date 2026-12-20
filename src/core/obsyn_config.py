"""Frozen configuration for OBSYN: columns, questionnaire scales, BMI classes, validation and model settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

RAW_FILE: str = "ObesityDataSet_raw_and_data_sinthetic.csv"
SOURCE_URL: str = "https://archive.ics.uci.edu/dataset/544"
TARGET: str = "NObeyesdad"
ORDINAL_ANSWERS: tuple[str, ...] = ("FCVC", "NCP", "CH2O", "FAF", "TUE")
BODY_COLUMNS: tuple[str, ...] = ("Height", "Weight")
CLASS_ORDER: tuple[str, ...] = ("Insufficient_Weight", "Normal_Weight", "Overweight_Level_I", "Overweight_Level_II",
                                "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III")
# Seuils d'IMC décrits par les auteurs du jeu de données (Palechor et de la Hoz Manotas, 2019).
BMI_EDGES: tuple[float, ...] = (0.0, 18.5, 25.0, 27.5, 30.0, 35.0, 40.0, 1e9)
FEATURE_SETS: dict[str, str] = {"all": "Habits + height and weight", "habits": "Habits only (no height, no weight)"}
N_FOLDS: int = 5


@dataclass(frozen=True)
class ModelConfig:
    """Logistic regression and LightGBM settings sized for about 2,000 rows."""

    logistic_c: float = 1.0
    n_estimators: int = 300
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_child_samples: int = 5
    random_state: int = 0


@dataclass(frozen=True)
class ObsynPathConfig:
    """Raw file and outputs."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    results_json_path: Path
    images_dir: Path


@dataclass(frozen=True)
class ObsynPipelineConfig:
    """Master immutable configuration."""

    paths: ObsynPathConfig
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def create_default(cls, root_dir: Path) -> ObsynPipelineConfig:
        """Default paths anchored at the project root."""
        root = root_dir.resolve()
        paths = ObsynPathConfig(project_root=root, raw_dir=root / "data" / "raw", artifacts_dir=root / "artifacts",
                                results_json_path=root / "artifacts" / "results.json", images_dir=root / "images")
        return cls(paths=paths)
