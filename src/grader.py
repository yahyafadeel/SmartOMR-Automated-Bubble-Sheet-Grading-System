import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config

COLOR_GREEN: Tuple[int, int, int] = (46, 184, 46)
COLOR_RED: Tuple[int, int, int] = (40, 40, 220)
COLOR_YELLOW: Tuple[int, int, int] = (0, 200, 255)
COLOR_CYAN: Tuple[int, int, int] = (210, 180, 30)
COLOR_ORANGE: Tuple[int, int, int] = (0, 140, 255)

def grade_sheet(
    warped_bgr: np.ndarray,
    bubble_grid: List[List[Dict]],
    predictions_grid: List[List[int]],
    answer_key: List[str],
    confidences_grid: Optional[List[List[float]]] = None,
) -> Dict:
    if len(answer_key) != config.NUM_QUESTIONS:
        raise ValueError(f"Answer key must contain exactly {config.NUM_QUESTIONS} answers.")

    overlay = warped_bgr.copy()
    results: List[Dict] = []
    score = 0
    low_conf_questions = 0
    radius = config.GRADER_OVERLAY_RADIUS_PX

    for q_idx in range(config.NUM_QUESTIONS):
        correct_opt = answer_key[q_idx].strip().upper()
        if correct_opt not in config.OPTIONS:
            raise ValueError(f"Invalid option '{correct_opt}' in answer key at Q{q_idx + 1}.")
        correct_col = config.OPTIONS.index(correct_opt)

        row_preds = predictions_grid[q_idx]
        row_bubbles = bubble_grid[q_idx]
        row_confs = confidences_grid[q_idx] if confidences_grid is not None else [1.0] * len(config.OPTIONS)

        filled_cols = [c for c, pred in enumerate(row_preds) if pred == 1]
        crossed_cols = [c for c, pred in enumerate(row_preds) if pred == 2]

        min_row_conf = float(min(row_confs))
        needs_review = min_row_conf < config.LOW_CONFIDENCE_THRESHOLD
        if needs_review:
            low_conf_questions += 1

        for c_col in crossed_cols:
            cx, cy = row_bubbles[c_col]["center"]
            cv2.circle(overlay, (cx, cy), radius + 2, COLOR_CYAN, 2, cv2.LINE_AA)

        for c_col, conf in enumerate(row_confs):
            if conf < config.LOW_CONFIDENCE_THRESHOLD:
                ux, uy = row_bubbles[c_col]["center"]
                cv2.circle(overlay, (ux, uy), radius + 6, COLOR_ORANGE, 1, cv2.LINE_AA)

        if len(filled_cols) == 0:
            status = "Unanswered (Crossed Out)" if crossed_cols else "Unanswered"
            selected_str = "-"
            is_correct = False
            cx, cy = row_bubbles[correct_col]["center"]
            cv2.circle(overlay, (cx, cy), radius + 3, COLOR_YELLOW, 3, cv2.LINE_AA)

        elif len(filled_cols) > 1:
            status = "Invalid (Multiple)"
            selected_str = ", ".join(config.OPTIONS[c] for c in filled_cols)
            is_correct = False
            for f_col in filled_cols:
                fx, fy = row_bubbles[f_col]["center"]
                cv2.circle(overlay, (fx, fy), radius + 3, COLOR_YELLOW, 3, cv2.LINE_AA)
            cx, cy = row_bubbles[correct_col]["center"]
            cv2.circle(overlay, (cx, cy), max(4, radius - 2), COLOR_GREEN, 2, cv2.LINE_AA)

        else:
            chosen_col = filled_cols[0]
            selected_str = config.OPTIONS[chosen_col]
            fx, fy = row_bubbles[chosen_col]["center"]

            if chosen_col == correct_col:
                status = "Correct"
                is_correct = True
                score += 1
                cv2.circle(overlay, (fx, fy), radius + 3, COLOR_GREEN, 3, cv2.LINE_AA)
            else:
                status = "Wrong"
                is_correct = False
                cv2.circle(overlay, (fx, fy), radius + 3, COLOR_RED, 3, cv2.LINE_AA)
                cx, cy = row_bubbles[correct_col]["center"]
                cv2.circle(overlay, (cx, cy), radius + 3, COLOR_GREEN, 2, cv2.LINE_AA)

        results.append(
            {
                "Question": f"Q{q_idx + 1:02d}",
                "Selected": selected_str,
                "Correct Answer": correct_opt,
                "Crossed Out": ", ".join(config.OPTIONS[c] for c in crossed_cols) if crossed_cols else "-",
                "Status": status,
                "Confidence (%)": round(min_row_conf * 100.0, 1),
                "Review": "Yes" if needs_review else "No",
                "Points": 1 if is_correct else 0,
            }
        )

    percentage = round((score / float(config.NUM_QUESTIONS)) * 100.0, 1)

    h, w = overlay.shape[:2]
    cv2.rectangle(overlay, (0, h - 46), (w, h), (25, 32, 42), -1)
    banner_text = f"SCORE: {score}/{config.NUM_QUESTIONS} ({percentage:.1f}%)"
    cv2.putText(
        overlay,
        banner_text,
        (16, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    legend_text = "Green:Correct | Red:Wrong | Yellow:Blank/Multi | Cyan:Crossed"
    cv2.putText(
        overlay,
        legend_text,
        (242, h - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (215, 225, 235),
        1,
        cv2.LINE_AA,
    )

    return {
        "score": score,
        "total": config.NUM_QUESTIONS,
        "percentage": percentage,
        "low_confidence_count": low_conf_questions,
        "results": results,
        "graded_overlay": overlay,
    }
