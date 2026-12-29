import os
from typing import Dict, List, Tuple

BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))

DATA_DIR: str = os.path.join(BASE_DIR, "data")
SYNTHETIC_DIR: str = os.path.join(DATA_DIR, "synthetic_dataset")
REAL_TEST_DIR: str = os.path.join(DATA_DIR, "real_test")
SAMPLES_DIR: str = os.path.join(DATA_DIR, "samples")
ARTIFACTS_DIR: str = os.path.join(BASE_DIR, "artifacts")

TEMPLATE_PATH: str = os.path.join(SAMPLES_DIR, "omr_template.png")
SAMPLE_PERFECT_PATH: str = os.path.join(SAMPLES_DIR, "sample_perfect.png")
SAMPLE_ERRORS_PATH: str = os.path.join(SAMPLES_DIR, "sample_with_errors.png")

MODEL_PATH: str = os.path.join(ARTIFACTS_DIR, "bubble_svm.joblib")
CM_PATH: str = os.path.join(ARTIFACTS_DIR, "bubble_cm.png")
COMPARISON_PATH: str = os.path.join(ARTIFACTS_DIR, "model_comparison.png")
METRICS_PATH: str = os.path.join(ARTIFACTS_DIR, "metrics.json")

NUM_QUESTIONS: int = 10
OPTIONS: List[str] = ["A", "B", "C", "D"]
DEFAULT_ANSWER_KEY: List[str] = ["A", "C", "B", "D", "A", "B", "C", "D", "A", "C"]

WARPED_WIDTH: int = 600
WARPED_HEIGHT: int = 800

ROW_Y_START: float = 0.24
ROW_Y_STEP: float = 0.072
COL_X_START: float = 0.30
COL_X_STEP: float = 0.165
BUBBLE_RADIUS_NORM: float = 0.024

ROI_SIZE: int = 40

EXPECTED_BUBBLE_RADIUS_PX: int = int(round(BUBBLE_RADIUS_NORM * WARPED_WIDTH))
EXPECTED_BUBBLE_DIAMETER_PX: int = EXPECTED_BUBBLE_RADIUS_PX * 2

MIN_BUBBLE_BOX_PX: int = int(round(EXPECTED_BUBBLE_DIAMETER_PX * 0.55))
MAX_BUBBLE_BOX_PX: int = int(round(EXPECTED_BUBBLE_DIAMETER_PX * 1.65))
MIN_ASPECT_RATIO: float = 0.65
MAX_ASPECT_RATIO: float = 1.45
CONTOUR_SEARCH_RADIUS_PX: int = int(round(EXPECTED_BUBBLE_RADIUS_PX * 0.95))

GRADER_OVERLAY_RADIUS_PX: int = EXPECTED_BUBBLE_RADIUS_PX + 2

USE_RED_CHANNEL: bool = True

ADAPTIVE_BLOCK_SIZE: int = 51
ADAPTIVE_C: int = 6
MORPH_KERNEL_SIZE: int = 3

CLASS_NAMES: List[str] = ["empty", "filled", "crossed_out"]
LABEL_MAP: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

SAMPLES_PER_CLASS: int = 300
RANDOM_SEED: int = 42
CV_FOLDS: int = 5
TEST_SIZE: float = 0.20

LOW_CONFIDENCE_THRESHOLD: float = 0.70

def get_normalized_bubble_centers() -> List[List[Tuple[float, float]]]:
    grid: List[List[Tuple[float, float]]] = []
    for q in range(NUM_QUESTIONS):
        y = ROW_Y_START + q * ROW_Y_STEP
        row: List[Tuple[float, float]] = [
            (COL_X_START + c * COL_X_STEP, y) for c in range(len(OPTIONS))
        ]
        grid.append(row)
    return grid

def ensure_project_dirs() -> None:
    for folder in (DATA_DIR, SYNTHETIC_DIR, REAL_TEST_DIR, SAMPLES_DIR, ARTIFACTS_DIR):
        os.makedirs(folder, exist_ok=True)
