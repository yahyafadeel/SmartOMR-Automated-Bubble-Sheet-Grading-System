import os
import sys
from typing import Any, Dict, List, Optional

import cv2
import joblib
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from src.features_and_train import extract_bubble_features
from src.grader import grade_sheet
from src.preprocess import preprocess_and_warp
from src.segment_bubbles import segment_bubbles

def _draw_detected_corners(image: np.ndarray, corners: Optional[np.ndarray]) -> np.ndarray:
    vis = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if corners is not None and len(corners) == 4:
        pts = corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 220, 0), thickness=4)
        for idx, (x, y) in enumerate(corners.astype(np.int32)):
            cv2.circle(vis, (int(x), int(y)), 10, (0, 0, 255), -1)
            cv2.putText(
                vis,
                str(idx + 1),
                (int(x) + 12, int(y) + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
    return vis

def process_omr_sheet(
    image: np.ndarray,
    answer_key: Optional[List[str]] = None,
    model_path: str = config.MODEL_PATH,
    clf: Any = None,
) -> Dict:
    key = answer_key if answer_key is not None else config.DEFAULT_ANSWER_KEY
    if len(key) != config.NUM_QUESTIONS:
        return {
            "success": False,
            "message": f"Answer key must have {config.NUM_QUESTIONS} items (got {len(key)}).",
            "score": 0,
            "total": config.NUM_QUESTIONS,
            "percentage": 0.0,
            "low_confidence_count": 0,
            "results": [],
            "stages": {},
        }

    model = clf
    if model is None:
        if not os.path.exists(model_path):
            return {
                "success": False,
                "message": (
                    f"Trained SVM model '{model_path}' not found. "
                    "Run 'python src/features_and_train.py' first."
                ),
                "score": 0,
                "total": config.NUM_QUESTIONS,
                "percentage": 0.0,
                "low_confidence_count": 0,
                "results": [],
                "stages": {},
            }
        model = joblib.load(model_path)

    ok, msg, warped, edged, corners = preprocess_and_warp(image)
    stages = {
        "detected_corners": _draw_detected_corners(image, corners) if image is not None else None,
        "canny_edges": edged,
        "warped": warped,
        "adaptive_thresh": None,
        "graded_overlay": None,
    }
    if not ok or warped is None:
        return {
            "success": False,
            "message": msg,
            "score": 0,
            "total": config.NUM_QUESTIONS,
            "percentage": 0.0,
            "low_confidence_count": 0,
            "results": [],
            "stages": stages,
        }

    bubble_grid, morph_thresh = segment_bubbles(warped)
    stages["adaptive_thresh"] = morph_thresh

    feature_batch = [
        extract_bubble_features(bubble["gray_roi"], bubble["thresh_roi"])
        for row in bubble_grid
        for bubble in row
    ]
    X_sheet = np.vstack(feature_batch)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_sheet)
        preds_flat = np.argmax(probs, axis=1).tolist()
        confs_flat = np.max(probs, axis=1).astype(float).tolist()
    else:
        preds_flat = model.predict(X_sheet).tolist()
        confs_flat = [1.0] * len(preds_flat)

    n_opts = len(config.OPTIONS)
    predictions_grid = [preds_flat[q * n_opts : (q + 1) * n_opts] for q in range(config.NUM_QUESTIONS)]
    confidences_grid = [confs_flat[q * n_opts : (q + 1) * n_opts] for q in range(config.NUM_QUESTIONS)]

    grade_out = grade_sheet(warped, bubble_grid, predictions_grid, key, confidences_grid=confidences_grid)
    stages["graded_overlay"] = grade_out["graded_overlay"]

    return {
        "success": True,
        "message": "Sheet graded successfully.",
        "score": grade_out["score"],
        "total": grade_out["total"],
        "percentage": grade_out["percentage"],
        "low_confidence_count": grade_out["low_confidence_count"],
        "results": grade_out["results"],
        "stages": stages,
    }
