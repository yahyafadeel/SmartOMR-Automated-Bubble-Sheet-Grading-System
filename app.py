import json
import os
from typing import Any, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import config
from src.pipeline import process_omr_sheet

st.set_page_config(
    page_title="SmartOMR v2 — Classical CV Grader",
    page_icon="📝",
    layout="wide",
)

@st.cache_resource
def load_cached_model(model_path: str) -> Tuple[Optional[Any], Optional[str]]:
    if not os.path.exists(model_path):
        return None, f"`{os.path.basename(model_path)}` not found. Run `python src/features_and_train.py`."
    try:
        model = joblib.load(model_path)
        return model, None
    except Exception as exc:
        return None, f"Failed to load model: {exc}"

def _decode_uploaded_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def _render_single_result(output: dict, source_name: str = "sheet") -> None:
    if not output["success"]:
        st.error(output["message"])
        stages = output.get("stages", {})
        if stages.get("canny_edges") is not None:
            with st.expander("View Edge & Corner Diagnostic (to troubleshoot framing)"):
                d1, d2 = st.columns(2)
                if stages.get("detected_corners") is not None:
                    d1.image(
                        _bgr_to_rgb(stages["detected_corners"]),
                        caption="Detected Border / Orientation",
                        width="stretch",
                    )
                d2.image(
                    stages["canny_edges"],
                    caption="Dilated Canny Edge Map",
                    width="stretch",
                )
        return

    results = output["results"]
    correct_cnt = sum(1 for r in results if r["Status"] == "Correct")
    wrong_cnt = sum(1 for r in results if r["Status"] == "Wrong")
    other_cnt = len(results) - correct_cnt - wrong_cnt
    low_conf = output.get("low_confidence_count", 0)

    if low_conf > 0:
        st.warning(
            f"{low_conf} question(s) have a bubble below {config.LOW_CONFIDENCE_THRESHOLD * 100:.0f}% "
            "confidence (marked with an outer orange ring). Please verify them visually."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final Score", f"{output['score']} / {output['total']}")
    m2.metric("Percentage", f"{output['percentage']:.1f}%")
    m3.metric("Correct", correct_cnt)
    m4.metric("Wrong / Blank / Multi", f"{wrong_cnt} / {other_cnt}")

    col_img, col_tbl = st.columns([1.1, 1.0])
    with col_img:
        st.subheader("Graded Sheet Overlay")
        st.image(
            _bgr_to_rgb(output["stages"]["graded_overlay"]),
            caption="Green=Correct | Red=Wrong | Yellow=Blank/Multi | Cyan=Crossed-Out | Orange=Low Confidence",
            width="stretch",
        )

    with col_tbl:
        st.subheader("Question-by-Question Breakdown")
        df = pd.DataFrame(results)
        st.dataframe(df, width="stretch", hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Breakdown CSV",
            data=csv_bytes,
            file_name=f"{os.path.splitext(source_name)[0]}_graded.csv",
            mime="text/csv",
            width="stretch",
        )

    with st.expander("CV Pipeline Steps & Evaluation Metrics", expanded=False):
        tab_stages, tab_eval = st.tabs(["Intermediate CV Stages", "Model Evaluation"])

        with tab_stages:
            stages = output["stages"]
            s1, s2, s3, s4 = st.columns(4)
            if stages.get("detected_corners") is not None:
                s1.image(
                    _bgr_to_rgb(stages["detected_corners"]),
                    caption="1. Detected 4-Point Border",
                    width="stretch",
                )
            if stages.get("canny_edges") is not None:
                s2.image(
                    stages["canny_edges"],
                    caption="2. Dilated Canny Edges",
                    width="stretch",
                )
            if stages.get("warped") is not None:
                s3.image(
                    _bgr_to_rgb(stages["warped"]),
                    caption=f"3. Perspective Warp ({config.WARPED_WIDTH}x{config.WARPED_HEIGHT})",
                    width="stretch",
                )
            if stages.get("adaptive_thresh") is not None:
                s4.image(
                    stages["adaptive_thresh"],
                    caption="4. Red-Channel Thresh + Morph",
                    width="stretch",
                )

        with tab_eval:
            e1, e2 = st.columns(2)
            if os.path.exists(config.CM_PATH):
                e1.image(config.CM_PATH, caption="RBF-SVM Confusion Matrix", width="stretch")
            else:
                e1.info("Run `python src/features_and_train.py` to generate the Confusion Matrix.")

            if os.path.exists(config.COMPARISON_PATH):
                e2.image(config.COMPARISON_PATH, caption="Baseline vs RBF-SVM", width="stretch")
            else:
                e2.info("Run `python src/features_and_train.py` to generate the comparison chart.")

            if os.path.exists(config.METRICS_PATH):
                with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
                svm_m = metrics.get("rbf_svm", {})
                base_m = metrics.get("baseline_threshold", {})
                st.caption(
                    f"5-Fold CV Macro F1: **{svm_m.get('cv_f1_macro_mean', 0):.4f}** "
                    f"(+/- {svm_m.get('cv_f1_macro_std', 0):.4f}) | "
                    f"Best Params: `{svm_m.get('best_params', {})}` | "
                    f"Threshold Baseline Acc: **{base_m.get('accuracy', 0):.4f}**"
                )

def main() -> None:
    st.title("SmartOMR v2: Classical CV & RBF-SVM Bubble Sheet Grader")
    st.caption(
        "100% Classical Computer Vision (OpenCV + NumPy) & Traditional ML (scikit-learn RBF-SVM) — "
        "Blue-Pen Red-Channel Optimized"
    )

    st.sidebar.header("Answer Key Configuration")
    if st.sidebar.button("Reset to Default Key", width="stretch"):
        for i, ans in enumerate(config.DEFAULT_ANSWER_KEY):
            st.session_state[f"key_q{i}"] = ans

    answer_key: List[str] = []
    cols_sb = st.sidebar.columns(2)
    for q_idx in range(config.NUM_QUESTIONS):
        default_opt = config.DEFAULT_ANSWER_KEY[q_idx]
        choice = cols_sb[q_idx % 2].selectbox(
            f"Q{q_idx + 1:02d}",
            config.OPTIONS,
            index=config.OPTIONS.index(default_opt),
            key=f"key_q{q_idx}",
        )
        answer_key.append(choice)

    st.sidebar.divider()
    st.sidebar.markdown("**System Readiness**")
    clf, model_err = load_cached_model(config.MODEL_PATH)
    if clf is not None:
        st.sidebar.success("Model loaded & cached in memory.")
    else:
        st.sidebar.error(model_err)

    input_mode = st.radio(
        "Select Input Source:",
        [
            "Live Webcam Capture",
            "Upload Photo (Single)",
            "Batch Grading (Multiple Photos)",
            "Load Demo Sample Sheet",
        ],
        horizontal=True,
    )

    if clf is None:
        st.stop()

    if input_mode == "Live Webcam Capture":
        cam_photo = st.camera_input(
            "Hold the printed sheet upright (portrait) so all 4 black border corners are visible"
        )
        if cam_photo is None:
            st.stop()
        input_image = _decode_uploaded_bytes(cam_photo.getvalue())
        if input_image is None:
            st.error("Could not decode webcam image.")
            st.stop()
        output = process_omr_sheet(input_image, answer_key=answer_key, clf=clf)
        _render_single_result(output, source_name="webcam_capture.png")

    elif input_mode == "Upload Photo (Single)":
        uploaded = st.file_uploader(
            "Upload an OMR sheet photo (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded is None:
            st.stop()
        input_image = _decode_uploaded_bytes(uploaded.getvalue())
        if input_image is None:
            st.error("Could not decode the uploaded image. Please try another file.")
            st.stop()
        output = process_omr_sheet(input_image, answer_key=answer_key, clf=clf)
        _render_single_result(output, source_name=uploaded.name)

    elif input_mode == "Batch Grading (Multiple Photos)":
        uploads = st.file_uploader(
            "Upload multiple OMR sheet photos for batch grading",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        if not uploads:
            st.info("Upload 2 or more photos to grade them all at once and export a single CSV.")
            st.stop()

        summary_rows = []
        outputs = []
        progress = st.progress(0.0)
        for idx, file_obj in enumerate(uploads):
            img = _decode_uploaded_bytes(file_obj.getvalue())
            if img is None:
                summary_rows.append(
                    {
                        "File": file_obj.name,
                        "Status": "Decode Error",
                        "Score": 0,
                        "Total": config.NUM_QUESTIONS,
                        "Percentage": 0.0,
                        "Low Conf Qs": 0,
                    }
                )
                outputs.append((file_obj.name, None))
            else:
                out = process_omr_sheet(img, answer_key=answer_key, clf=clf)
                outputs.append((file_obj.name, out))
                row = {
                    "File": file_obj.name,
                    "Status": "OK" if out["success"] else out["message"],
                    "Score": out["score"],
                    "Total": out["total"],
                    "Percentage": out["percentage"],
                    "Low Conf Qs": out.get("low_confidence_count", 0),
                }
                if out["success"]:
                    for r in out["results"]:
                        row[r["Question"]] = r["Selected"]
                summary_rows.append(row)
            progress.progress((idx + 1) / float(len(uploads)))

        batch_df = pd.DataFrame(summary_rows)
        st.subheader("Batch Grading Summary")
        st.dataframe(batch_df, width="stretch", hide_index=True)

        st.download_button(
            label="Download Batch Grades CSV",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="smartomr_batch_grades.csv",
            mime="text/csv",
            width="stretch",
        )

        valid_names = [name for name, out in outputs if out is not None and out["success"]]
        if valid_names:
            chosen = st.selectbox("Preview graded overlay for:", valid_names)
            for name, out in outputs:
                if name == chosen and out is not None:
                    st.image(
                        _bgr_to_rgb(out["stages"]["graded_overlay"]),
                        caption=f"{name} — {out['score']}/{out['total']} ({out['percentage']:.1f}%)",
                        width=520,
                    )
                    break

    elif input_mode == "Load Demo Sample Sheet":
        c1, c2 = st.columns(2)
        if c1.button("Load Sample Perfect Sheet (10/10)", width="stretch"):
            st.session_state["demo_file"] = config.SAMPLE_PERFECT_PATH
        if c2.button("Load Sample With Errors (3D Tilt / empty+X / filled+X)", width="stretch"):
            st.session_state["demo_file"] = config.SAMPLE_ERRORS_PATH

        demo_path = st.session_state.get("demo_file", config.SAMPLE_ERRORS_PATH)
        if not os.path.exists(demo_path):
            st.warning(
                f"Demo file `{os.path.basename(demo_path)}` not found. "
                "Run `python src/generate_sheet.py` first."
            )
            st.stop()

        input_image = cv2.imread(demo_path)
        st.info(f"Loaded demo sheet: `{os.path.basename(demo_path)}`")
        output = process_omr_sheet(input_image, answer_key=answer_key, clf=clf)
        _render_single_result(output, source_name=os.path.basename(demo_path))

if __name__ == "__main__":
    main()
