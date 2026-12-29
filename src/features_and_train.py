import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from src.generate_sheet import generate_synthetic_dataset

def _create_radial_masks(size: int = config.ROI_SIZE) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    dist = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)

    center_mask = dist <= 7.0
    border_mask = (dist > 8.0) & (dist <= 15.0)
    inner_mask = dist <= 13.0
    outer_mask = dist > 15.5
    return center_mask, border_mask, inner_mask, outer_mask

_CENTER_MASK, _BORDER_MASK, _INNER_MASK, _OUTER_MASK = _create_radial_masks(config.ROI_SIZE)

def extract_bubble_features(gray_roi: np.ndarray, thresh_roi: Optional[np.ndarray] = None) -> np.ndarray:
    size = config.ROI_SIZE
    if gray_roi.shape != (size, size):
        gray_roi = cv2.resize(gray_roi, (size, size), interpolation=cv2.INTER_AREA)

    if thresh_roi is None:
        blurred = cv2.GaussianBlur(gray_roi, (3, 3), 0)
        thresh_roi = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=config.ADAPTIVE_BLOCK_SIZE,
            C=config.ADAPTIVE_C,
        )
        k = config.MORPH_KERNEL_SIZE
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        thresh_roi = cv2.morphologyEx(thresh_roi, cv2.MORPH_OPEN, kernel, iterations=1)
        thresh_roi = cv2.morphologyEx(thresh_roi, cv2.MORPH_CLOSE, kernel, iterations=1)
    elif thresh_roi.shape != (size, size):
        thresh_roi = cv2.resize(thresh_roi, (size, size), interpolation=cv2.INTER_NEAREST)

    ink_bin = (thresh_roi > 127).astype(np.float32)
    gray_norm = gray_roi.astype(np.float32) / 255.0

    inner_fill_ratio = float(np.mean(ink_bin[_INNER_MASK]))
    overall_fill_ratio = float(np.mean(ink_bin))

    inner_pixels = gray_norm[_INNER_MASK]
    intensity_mean = float(np.mean(inner_pixels))
    intensity_std = float(np.std(inner_pixels))

    center_ink_ratio = float(np.mean(ink_bin[_CENTER_MASK]))
    border_ink_ratio = float(np.mean(ink_bin[_BORDER_MASK]))
    center_vs_border = (center_ink_ratio + 1e-3) / (border_ink_ratio + 1e-3)
    outer_ink_ratio = float(np.mean(ink_bin[_OUTER_MASK]))

    moments = cv2.moments(thresh_roi)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    features = np.concatenate(
        [
            np.array(
                [
                    inner_fill_ratio,
                    overall_fill_ratio,
                    intensity_mean,
                    intensity_std,
                    center_ink_ratio,
                    border_ink_ratio,
                    center_vs_border,
                    outer_ink_ratio,
                ],
                dtype=np.float32,
            ),
            hu_log.astype(np.float32),
        ]
    )
    return features

def load_dataset(dataset_dir: str = config.SYNTHETIC_DIR) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.isdir(dataset_dir):
        print(f"'{dataset_dir}' not found. Generating dataset...")
        generate_synthetic_dataset(output_dir=dataset_dir)

    features_list: List[np.ndarray] = []
    labels_list: List[int] = []

    for cls_name, cls_id in config.LABEL_MAP.items():
        cls_dir = os.path.join(dataset_dir, cls_name)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")

        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            fpath = os.path.join(cls_dir, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            features_list.append(extract_bubble_features(img))
            labels_list.append(cls_id)

    if not features_list:
        raise RuntimeError(f"No valid images found in '{dataset_dir}'.")

    return np.vstack(features_list), np.array(labels_list, dtype=np.int32)

def _fit_fill_ratio_baseline(X_train: np.ndarray, y_train: np.ndarray) -> Tuple[float, float]:
    med_empty = float(np.median(X_train[y_train == 0, 0]))
    med_filled = float(np.median(X_train[y_train == 1, 0]))
    med_crossed = float(np.median(X_train[y_train == 2, 0]))

    t_low = 0.5 * (med_empty + med_crossed)
    t_high = 0.5 * (med_crossed + med_filled)
    return t_low, t_high

def _predict_fill_ratio_baseline(X: np.ndarray, t_low: float, t_high: float) -> np.ndarray:
    vals = X[:, 0]
    preds = np.zeros(len(vals), dtype=np.int32)
    preds[(vals >= t_low) & (vals < t_high)] = 2
    preds[vals >= t_high] = 1
    return preds

def save_confusion_matrix(cm: np.ndarray, output_path: str = config.CM_PATH) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=200)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(config.CLASS_NAMES)),
        yticks=np.arange(len(config.CLASS_NAMES)),
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
        ylabel="True Bubble State",
        xlabel="Predicted Bubble State",
        title="SmartOMR v2 — RBF-SVM Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def save_model_comparison(
    baseline_acc: float,
    baseline_f1: float,
    svm_acc: float,
    svm_f1: float,
    output_path: str = config.COMPARISON_PATH,
) -> None:
    labels = ["Fill-Ratio\nThreshold Baseline", "15-D Handcrafted\nRBF-SVM (Tuned)"]
    acc_vals = [baseline_acc * 100.0, svm_acc * 100.0]
    f1_vals = [baseline_f1 * 100.0, svm_f1 * 100.0]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
    rects1 = ax.bar(x - width / 2, acc_vals, width, label="Accuracy (%)", color="#4E79A7")
    rects2 = ax.bar(x + width / 2, f1_vals, width, label="Macro F1 (%)", color="#59A14F")

    ax.set_ylabel("Score (%)")
    ax.set_title("Baseline vs RBF-SVM (Holdout Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for rect in list(rects1) + list(rects2):
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def train_and_evaluate(
    dataset_dir: str = config.SYNTHETIC_DIR,
    model_path: str = config.MODEL_PATH,
    cm_path: str = config.CM_PATH,
    comparison_path: str = config.COMPARISON_PATH,
    metrics_path: str = config.METRICS_PATH,
) -> Dict:
    config.ensure_project_dirs()
    X, y = load_dataset(dataset_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_SEED
    )

    t_low, t_high = _fit_fill_ratio_baseline(X_train, y_train)
    y_base_pred = _predict_fill_ratio_baseline(X_test, t_low, t_high)
    base_acc = float(accuracy_score(y_test, y_base_pred))
    base_prec, base_rec, base_f1, _ = precision_recall_fscore_support(
        y_test, y_base_pred, average="macro", zero_division=0
    )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, random_state=config.RANDOM_SEED)),
        ]
    )
    param_grid = {
        "svm__C": [1.0, 5.0, 10.0, 20.0],
        "svm__gamma": ["scale", 0.05, 0.1],
    }
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    grid = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_clf = grid.best_estimator_
    best_params = grid.best_params_
    best_cv_f1 = float(grid.best_score_)
    best_idx = grid.best_index_
    cv_std = float(grid.cv_results_["std_test_score"][best_idx])

    y_pred = best_clf.predict(X_test)
    svm_acc = float(accuracy_score(y_test, y_pred))
    svm_prec, svm_rec, svm_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(
        y_test, y_pred, target_names=config.CLASS_NAMES, output_dict=True, zero_division=0
    )

    print("=== SmartOMR v2 Bubble Classifier Evaluation ===")
    print(f"Dataset: Total={len(X)}, Train={len(X_train)}, Test={len(X_test)}, Features={X.shape[1]}")
    print(f"\n[Baseline] Fill-Ratio Threshold (t_low={t_low:.3f}, t_high={t_high:.3f})")
    print(f"  Accuracy : {base_acc:.4f} | Macro F1: {base_f1:.4f}")
    print(f"\n[RBF-SVM] 5-Fold Stratified CV Best Params: {best_params}")
    print(f"  CV Macro F1 : {best_cv_f1:.4f} (+/- {cv_std:.4f})")
    print(f"  Test Acc    : {svm_acc:.4f} | Macro Prec: {svm_prec:.4f} | Macro Rec: {svm_rec:.4f} | Macro F1: {svm_f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=config.CLASS_NAMES, digits=4, zero_division=0))

    save_confusion_matrix(cm, output_path=cm_path)
    save_model_comparison(base_acc, float(base_f1), svm_acc, float(svm_f1), output_path=comparison_path)
    joblib.dump(best_clf, model_path)

    metrics = {
        "note": "Evaluated on synthetic dataset (blue-pen Red channel + empty+X + filled+X). Use scripts/evaluate_real.py on photographed printed sheets for real-world validation.",
        "dataset": {
            "total_samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "num_features": int(X.shape[1]),
            "classes": config.CLASS_NAMES,
            "use_red_channel": config.USE_RED_CHANNEL,
        },
        "baseline_threshold": {
            "t_low": round(t_low, 4),
            "t_high": round(t_high, 4),
            "accuracy": round(base_acc, 4),
            "precision_macro": round(float(base_prec), 4),
            "recall_macro": round(float(base_rec), 4),
            "f1_macro": round(float(base_f1), 4),
        },
        "rbf_svm": {
            "best_params": best_params,
            "cv_folds": config.CV_FOLDS,
            "cv_f1_macro_mean": round(best_cv_f1, 4),
            "cv_f1_macro_std": round(cv_std, 4),
            "test_accuracy": round(svm_acc, 4),
            "test_precision_macro": round(float(svm_prec), 4),
            "test_recall_macro": round(float(svm_rec), 4),
            "test_f1_macro": round(float(svm_f1), 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": report_dict,
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model      -> {model_path}")
    print(f"Saved CM plot    -> {cm_path}")
    print(f"Saved comparison -> {comparison_path}")
    print(f"Saved metrics    -> {metrics_path}")
    return metrics

if __name__ == "__main__":
    train_and_evaluate()
