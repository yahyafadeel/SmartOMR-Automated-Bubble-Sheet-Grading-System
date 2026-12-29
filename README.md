# SmartOMR v2: Automated Bubble Sheet Grading System

**SmartOMR v2** is a modular undergraduate Computer Vision project for a **5-member team** that grades 10-question multiple-choice bubble sheets (`A–D`, 1 point each) using **100% Classical Computer Vision** (`OpenCV` + `NumPy`) and a **traditional Machine Learning classifier** (`scikit-learn` RBF-SVM) — zero deep learning or external OMR packages.

## Key Upgrades in v2
- **Blue Ballpoint Pen Optimization (`Red channel`):** Extracts OpenCV's Red channel (`BGR[:, :, 2]`) so blue pen ink absorbs red light and appears dark and sharp under a laptop webcam.
- **Realistic `crossed_out` Class:** Covers **both** hollow bubble + `X` (`empty_x`) **and** filled bubble + `X` (`filled_x`), plus varied solid/scribble/lighter fills (900 synthetic patches total).
- **True 3D Perspective Camera Simulation:** `sample_with_errors.png` uses `cv2.warpPerspective` keystone distortion instead of 2D affine rotation.
- **Explainable ML Evaluation:** Compares a simple **Fill-Ratio Threshold Baseline** against a **5-Fold Stratified CV GridSearch RBF-SVM** and saves `artifacts/metrics.json`, `bubble_cm.png`, and `model_comparison.png`.
- **Single-Sheet & Batch Grading UI:** Laptop webcam primary mode, `@st.cache_resource` model caching, `predict_proba()` confidence warnings (`< 70%`), portrait orientation warning, and CSV export.

## Project Structure & 5-Member Division

| Member | Files | Core Responsibility |
| :--- | :--- | :--- |
| **Member 1** | `config.py`, `src/generate_sheet.py` | Unified geometry/settings, printable sheet, 3D perspective samples, 900-image blue-pen dataset (`empty`, `filled`, `empty+X`, `filled+X`) |
| **Member 2** | `src/preprocess.py` | Shared Red-channel extractor, Grayscale border detection, Canny + dilation, dark-desk Otsu fallback, portrait warning, 4-point warp (`600x800`) |
| **Member 3** | `src/segment_bubbles.py` | Red-channel adaptive thresholding, morphological opening/closing, dynamic contour bounds, area+distance centroid refinement, explicit padding |
| **Member 4** | `src/features_and_train.py`, `scripts/evaluate_real.py` | 15-D handcrafted features, Fill-Ratio Threshold baseline, 5-Fold Stratified CV RBF-SVM, `metrics.json`, plots, and real-photo evaluation script |
| **Member 5** | `src/grader.py`, `src/pipeline.py`, `app.py` | Grading logic & complete legend, model caching, `predict_proba` confidence review flags, Streamlit UI (Webcam / Upload / Batch CSV / Demo) |

## Quickstart Commands

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Template, Samples & 900-Bubble Dataset
```bash
python src/generate_sheet.py
```

### 3. Train & Evaluate (Baseline vs 5-Fold CV RBF-SVM)
```bash
python src/features_and_train.py
```
Outputs inside `artifacts/`: `bubble_svm.joblib`, `bubble_cm.png`, `model_comparison.png`, and `metrics.json`.

### 4. Launch the Live Streamlit Demo
```bash
streamlit run app.py
```

### 5. (Optional) Evaluate Real Photographed Printed Sheets
1. Create the labels template:
   ```bash
   python scripts/evaluate_real.py --create-template
   ```
2. Print `data/samples/omr_template.png`, fill 3–5 sheets with a blue pen, place photos in `data/real_test/`, and fill ground-truth answers in `data/real_test/labels.csv` (`-` for blank, `MULTI` for multiple marks).
3. Run:
   ```bash
   python scripts/evaluate_real.py
   ```
