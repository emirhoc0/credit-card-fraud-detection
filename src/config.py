"""Central configuration: paths, random seed, and column conventions.

Every other module imports from here instead of hardcoding paths or seeds,
so reproducibility and directory layout only need to be changed in one place.
"""

from pathlib import Path

RANDOM_SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "creditcard.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models"
FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"

TARGET_COL: str = "Class"
SCALE_COLUMNS: tuple[str, ...] = ("Time", "Amount")
TEST_SIZE: float = 0.2

STRATEGIES: tuple[str, ...] = ("none", "undersample", "smote")

KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"

for _dir in (MODELS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
