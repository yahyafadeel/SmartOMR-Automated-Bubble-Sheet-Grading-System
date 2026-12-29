import argparse
import csv
import json
import os
import sys
from typing import Dict, List

import cv2
import joblib
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from src.features_and_train import extract_bubble_features
from src.preprocess import preprocess_and_warp
from src.segment_bubbles import segment_bubbles

LABELS_PATH = os.path.join(config.REAL_TEST_DIR, "labels.csv")
REPORT_PATH = os.path.join(config.ARTIFACTS_DIR, "real_eval_metrics.json")

def create_labels_template(path: str = LABELS_PATH) -> None:
    config.ensure_project_dirs()
    headers = ["filename"] + [f"Q{i + 1:02d}" for i in range(config.NUM_QUESTIONS)]
    example_row = ["sheet_01.jpg"] + list(config.DEFAULT_ANSWER_KEY)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerow(example_row)
    print(f"[evaluate_real] Created template CSV at: {path}")
    print("Put your photographed sheets in data/real_test/ and update rows in labels.csv.")

def _predict_sheet_selections(img: np.ndarray, clf) -> Dict:
    ok, msg, warped, _, _ = preprocess_and_warp(img)
    if not ok or warped is None:
        return {"ok": False, "message": msg, "selections": []}

    bubble_grid, _ = segment_bubbles(warped)
    feats = [extract_bubble_features(b["gray_roi"], b["thresh_roi"]) for row in bubble_grid for b in row]
    preds = clf.predict(np.vstack(feats)).tolist()

    selections: List[str] = []
    for q in range(config.NUM_QUESTIONS):
        row_preds = preds[q * len(config.OPTIONS) : (q + 1) * len(config.OPTIONS)]
        filled_cols = [c for c, p in enumerate(row_preds) if p == 1]
        if len(filled_cols) == 0:
            selections.append("-")
        elif len(filled_cols) > 1:
            selections.append("MULTI")
        else:
            selections.append(config.OPTIONS[filled_cols[0]])
    return {"ok": True, "message": msg, "selections": selections}

def evaluate_real_folder(labels_path: str = LABELS_PATH) -> None:
    if not os.path.exists(labels_path):
        print(f"[evaluate_real] '{labels_path}' not found.")
        print("Run `python scripts/evaluate_real.py --create-template` first.")
        return

    if not os.path.exists(config.MODEL_PATH):
        print(f"[evaluate_real] Model '{config.MODEL_PATH}' not found.")
        print("Run `python src/features_and_train.py` first.")
        return

    clf = joblib.load(config.MODEL_PATH)
    total_sheets = 0
    detected_sheets = 0
    total_questions = 0
    correct_questions = 0
    per_sheet: List[Dict] = []

    with open(labels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row["filename"].strip()
            fpath = os.path.join(config.REAL_TEST_DIR, fname)
            if not os.path.exists(fpath):
                print(f"  [SKIP] File not found: {fname}")
                continue

            total_sheets += 1
            img = cv2.imread(fpath)
            if img is None:
                print(f"  [FAIL] Could not read image: {fname}")
                continue

            res = _predict_sheet_selections(img, clf)
            if not res["ok"]:
                print(f"  [FAIL] {fname}: {res['message']}")
                per_sheet.append({"filename": fname, "detected": False, "message": res["message"]})
                continue

            detected_sheets += 1
            gt = [row[f"Q{i + 1:02d}"].strip().upper() for i in range(config.NUM_QUESTIONS)]
            pred = res["selections"]
            matches = sum(1 for g, p in zip(gt, pred) if g == p)
            total_questions += config.NUM_QUESTIONS
            correct_questions += matches

            sheet_acc = round(100.0 * matches / config.NUM_QUESTIONS, 1)
            print(f"  [OK] {fname}: {matches}/{config.NUM_QUESTIONS} ({sheet_acc:.1f}%)")
            per_sheet.append({"filename": fname, "detected": True, "correct": matches, "accuracy_pct": sheet_acc})

    if total_questions == 0:
        print("[evaluate_real] No valid sheets evaluated yet.")
        return

    overall_acc = round(100.0 * correct_questions / total_questions, 2)
    det_rate = round(100.0 * detected_sheets / total_sheets, 2) if total_sheets else 0.0
    print("\n=== Real-World Evaluation Summary ===")
    print(f"Sheet Detection Rate : {detected_sheets}/{total_sheets} ({det_rate:.1f}%)")
    print(f"Question Accuracy    : {correct_questions}/{total_questions} ({overall_acc:.2f}%)")

    summary = {
        "total_sheets": total_sheets,
        "detected_sheets": detected_sheets,
        "detection_rate_pct": det_rate,
        "total_questions": total_questions,
        "correct_questions": correct_questions,
        "question_accuracy_pct": overall_acc,
        "sheets": per_sheet,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[evaluate_real] Saved summary to: {REPORT_PATH}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SmartOMR v2 on real photographed sheets.")
    parser.add_argument("--create-template", action="store_true", help="Create labels.csv template.")
    args = parser.parse_args()
    if args.create_template:
        create_labels_template()
    else:
        evaluate_real_folder()

if __name__ == "__main__":
    main()
