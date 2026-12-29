import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config

def _to_ink_channel(bgr_img: np.ndarray) -> np.ndarray:
    if bgr_img.ndim == 2:
        return bgr_img
    if config.USE_RED_CHANNEL:
        return bgr_img[:, :, 2]
    return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

def _sample_blue_pen_bgr(rng: np.random.Generator) -> Tuple[int, int, int]:
    b = int(rng.integers(140, 225))
    g = int(rng.integers(35, 95))
    r = int(rng.integers(12, 55))
    return (b, g, r)

def draw_omr_sheet(
    sheet_w: int = 1200,
    sheet_h: int = 1600,
    margin: int = 60,
    marks: Optional[Dict[Tuple[int, int], str]] = None,
) -> np.ndarray:
    canvas = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)

    frame_x0, frame_y0 = margin, margin
    frame_x1, frame_y1 = sheet_w - margin, sheet_h - margin
    frame_w = frame_x1 - frame_x0
    frame_h = frame_y1 - frame_y0

    border_thickness = max(8, int(round(sheet_w * 0.01)))
    cv2.rectangle(
        canvas,
        (frame_x0, frame_y0),
        (frame_x1, frame_y1),
        (15, 15, 15),
        thickness=border_thickness,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    title_x = frame_x0 + int(0.06 * frame_w)
    title_y = frame_y0 + int(0.065 * frame_h)
    cv2.putText(
        canvas,
        "SmartOMR v2 - Answer Sheet",
        (title_x, title_y),
        font,
        sheet_w / 1000.0,
        (20, 20, 20),
        3,
        cv2.LINE_AA,
    )

    sub_y = frame_y0 + int(0.115 * frame_h)
    cv2.putText(
        canvas,
        "Use blue or black pen. Fill bubbles completely.",
        (title_x, sub_y),
        font,
        sheet_w / 1700.0,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )

    div_y = frame_y0 + int(0.145 * frame_h)
    cv2.line(
        canvas,
        (frame_x0 + int(0.04 * frame_w), div_y),
        (frame_x1 - int(0.04 * frame_w), div_y),
        (140, 140, 140),
        2,
    )

    header_y = frame_y0 + int(0.185 * frame_h)
    for c_idx, opt in enumerate(config.OPTIONS):
        cx = frame_x0 + int((config.COL_X_START + c_idx * config.COL_X_STEP) * frame_w)
        cv2.putText(
            canvas,
            opt,
            (cx - int(0.012 * frame_w), header_y),
            font,
            sheet_w / 1150.0,
            (25, 25, 25),
            3,
            cv2.LINE_AA,
        )

    radius = int(round(config.BUBBLE_RADIUS_NORM * frame_w))
    grid = config.get_normalized_bubble_centers()
    marks = marks or {}
    blue_pen_bgr = (195, 65, 25)

    for q_idx in range(config.NUM_QUESTIONS):
        row_y = frame_y0 + int(grid[q_idx][0][1] * frame_h)
        q_label_x = frame_x0 + int(0.10 * frame_w)
        cv2.putText(
            canvas,
            f"Q{q_idx + 1:02d}",
            (q_label_x, row_y + int(0.01 * frame_h)),
            font,
            sheet_w / 1350.0,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )

        for c_idx in range(len(config.OPTIONS)):
            nx, ny = grid[q_idx][c_idx]
            cx = frame_x0 + int(round(nx * frame_w))
            cy = frame_y0 + int(round(ny * frame_h))

            cv2.circle(canvas, (cx, cy), radius, (30, 30, 30), 3, cv2.LINE_AA)

            state = marks.get((q_idx, c_idx), "empty")
            if state in ("filled", "filled_cross"):
                cv2.circle(
                    canvas,
                    (cx, cy),
                    max(2, radius - 3),
                    blue_pen_bgr,
                    -1,
                    cv2.LINE_AA,
                )

            if state in ("crossed_out", "filled_cross"):
                ext = int(round(radius * (1.28 if state == "filled_cross" else 0.98)))
                stroke = max(4, int(round(radius * 0.18)))
                cv2.line(canvas, (cx - ext, cy - ext), (cx + ext, cy + ext), (170, 40, 15), stroke, cv2.LINE_AA)
                cv2.line(canvas, (cx - ext, cy + ext), (cx + ext, cy - ext), (170, 40, 15), stroke, cv2.LINE_AA)

    return canvas

def simulate_camera_capture(
    sheet_img: np.ndarray,
    perspective_strength: float = 0.045,
    lighting_gradient: bool = True,
    noise_std: float = 3.5,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = sheet_img.shape[:2]
    pad = 130
    desk = np.full((h + 2 * pad, w + 2 * pad, 3), 165, dtype=np.uint8)
    desk[pad : pad + h, pad : pad + w] = sheet_img

    dh, dw = desk.shape[:2]
    src = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)

    dx = dw * perspective_strength
    dy = dh * (perspective_strength * 0.55)
    dst = np.array(
        [
            [dx * 0.9, dy * 0.6],
            [dw - 1 - dx * 0.55, dy * 0.25],
            [dw - 1 - dx * 0.2, dh - 1 - dy * 0.35],
            [dx * 0.35, dh - 1 - dy * 0.7],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        desk, matrix, (dw, dh), borderMode=cv2.BORDER_CONSTANT, borderValue=(150, 150, 150)
    )

    if lighting_gradient:
        yy, xx = np.mgrid[0:dh, 0:dw]
        grad = 0.84 + 0.18 * (xx / float(dw)) - 0.09 * (yy / float(dh))
        grad = np.clip(grad, 0.70, 1.06)[..., None]
        warped = np.clip(warped.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    if noise_std > 0:
        noise = rng.normal(0.0, noise_std, size=warped.shape)
        warped = np.clip(warped.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return warped

def _draw_filled_mark(
    img_bgr: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    rng: np.random.Generator,
) -> Tuple[int, int, int]:
    ink_bgr = _sample_blue_pen_bgr(rng) if rng.random() < 0.85 else (int(rng.integers(20, 65)),) * 3
    mode = rng.choice(["solid", "scribble", "partial_heavy"], p=[0.50, 0.35, 0.15])
    fill_r = max(4, radius - int(rng.integers(1, 3)))

    if mode == "solid":
        cv2.circle(img_bgr, (cx, cy), fill_r, ink_bgr, -1, cv2.LINE_AA)
    elif mode == "scribble":
        cv2.circle(img_bgr, (cx, cy), max(3, fill_r - 1), ink_bgr, -1, cv2.LINE_AA)
        for _ in range(int(rng.integers(3, 7))):
            ox = cx + int(rng.integers(-3, 4))
            oy = cy + int(rng.integers(-3, 4))
            r_sub = max(2, fill_r - int(rng.integers(1, 4)))
            shift = int(rng.integers(-15, 25))
            tone = tuple(int(np.clip(c + shift, 5, 240)) for c in ink_bgr)
            cv2.circle(img_bgr, (ox, oy), r_sub, tone, -1, cv2.LINE_AA)
    else:
        for _ in range(int(rng.integers(7, 12))):
            a1 = rng.uniform(0, 2 * np.pi)
            a2 = a1 + np.pi + rng.uniform(-0.7, 0.7)
            rr = fill_r * rng.uniform(0.65, 1.0)
            p1 = (int(round(cx + rr * np.cos(a1))), int(round(cy + rr * np.sin(a1))))
            p2 = (int(round(cx + rr * np.cos(a2))), int(round(cy + rr * np.sin(a2))))
            cv2.line(img_bgr, p1, p2, ink_bgr, int(rng.choice([2, 3])), cv2.LINE_AA)
        cv2.circle(img_bgr, (cx, cy), max(3, fill_r - 3), ink_bgr, -1, cv2.LINE_AA)

    return ink_bgr

def _draw_x_mark(
    img_bgr: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    ext_range: Tuple[float, float],
    rng: np.random.Generator,
) -> None:
    ink_bgr = _sample_blue_pen_bgr(rng) if rng.random() < 0.85 else (int(rng.integers(15, 65)),) * 3
    stroke = int(rng.choice([2, 3, 4]))
    ext = int(round(radius * rng.uniform(*ext_range)))
    j1 = int(rng.integers(-2, 3))
    j2 = int(rng.integers(-2, 3))

    x0, y0 = max(1, cx - ext + j1), max(1, cy - ext)
    x1, y1 = min(config.ROI_SIZE - 2, cx + ext), min(config.ROI_SIZE - 2, cy + ext + j2)
    x2, y2 = max(1, cx - ext), min(config.ROI_SIZE - 2, cy + ext + j1)
    x3, y3 = min(config.ROI_SIZE - 2, cx + ext + j2), max(1, cy - ext)

    cv2.line(img_bgr, (x0, y0), (x1, y1), ink_bgr, stroke, cv2.LINE_AA)
    cv2.line(img_bgr, (x2, y2), (x3, y3), ink_bgr, stroke, cv2.LINE_AA)

def generate_synthetic_bubble(label_name: str, rng: np.random.Generator, subtype: Optional[str] = None) -> np.ndarray:
    size = config.ROI_SIZE
    paper_val = int(rng.integers(218, 253))
    img_bgr = np.full((size, size, 3), paper_val, dtype=np.uint8)

    if rng.random() < 0.75:
        gx = np.linspace(rng.uniform(-14, 0), rng.uniform(0, 14), size)
        gy = np.linspace(rng.uniform(-12, 0), rng.uniform(0, 12), size)
        grad = (gx[None, :] + gy[:, None])[..., None]
        img_bgr = np.clip(img_bgr.astype(np.float32) + grad, 0, 255).astype(np.uint8)

    cx = size // 2 + int(rng.integers(-2, 3))
    cy = size // 2 + int(rng.integers(-2, 3))
    radius = int(rng.integers(config.EXPECTED_BUBBLE_RADIUS_PX - 2, config.EXPECTED_BUBBLE_RADIUS_PX + 2))
    ring_thick = int(rng.choice([1, 2]))
    ring_tone = int(rng.integers(25, 75))

    cv2.circle(img_bgr, (cx, cy), radius, (ring_tone, ring_tone, ring_tone), ring_thick, cv2.LINE_AA)

    if label_name == "empty":
        if rng.random() < 0.25:
            sx = int(rng.integers(4, size - 4))
            sy = int(rng.integers(4, size - 4))
            cv2.circle(img_bgr, (sx, sy), 1, (int(rng.integers(115, 175)),) * 3, -1)

    elif label_name == "filled":
        _draw_filled_mark(img_bgr, cx, cy, radius, rng)

    elif label_name == "crossed_out":
        chosen_sub = subtype if subtype is not None else rng.choice(["empty_x", "filled_x"])
        if chosen_sub == "filled_x":
            _draw_filled_mark(img_bgr, cx, cy, radius, rng)
            _draw_x_mark(img_bgr, cx, cy, radius, ext_range=(1.15, 1.40), rng=rng)
        else:
            _draw_x_mark(img_bgr, cx, cy, radius, ext_range=(0.78, 1.15), rng=rng)
    else:
        raise ValueError(f"Unknown synthetic bubble class: {label_name}")

    gray = _to_ink_channel(img_bgr)

    noise = rng.normal(0.0, rng.uniform(3.0, 9.0), size=gray.shape)
    noisy = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        noisy = cv2.GaussianBlur(noisy, (3, 3), 0.5)
    return noisy

def generate_synthetic_dataset(
    output_dir: str = config.SYNTHETIC_DIR,
    samples_per_class: int = config.SAMPLES_PER_CLASS,
    seed: int = config.RANDOM_SEED,
) -> int:
    rng = np.random.default_rng(seed)
    total = 0

    for cls_name in config.CLASS_NAMES:
        cls_dir = os.path.join(output_dir, cls_name)
        os.makedirs(cls_dir, exist_ok=True)
        for idx in range(samples_per_class):
            subtype = None
            if cls_name == "crossed_out":
                subtype = "empty_x" if idx < (samples_per_class // 2) else "filled_x"
            patch = generate_synthetic_bubble(cls_name, rng, subtype=subtype)
            out_path = os.path.join(cls_dir, f"{cls_name}_{idx:03d}.png")
            cv2.imwrite(out_path, patch)
            total += 1

    return total

def main() -> None:
    config.ensure_project_dirs()

    template_img = draw_omr_sheet(sheet_w=1200, sheet_h=1600, margin=60, marks=None)
    cv2.imwrite(config.TEMPLATE_PATH, template_img)

    perfect_marks: Dict[Tuple[int, int], str] = {
        (q_idx, config.OPTIONS.index(ans)): "filled"
        for q_idx, ans in enumerate(config.DEFAULT_ANSWER_KEY)
    }
    perfect_img = draw_omr_sheet(sheet_w=1200, sheet_h=1600, margin=60, marks=perfect_marks)
    cv2.imwrite(config.SAMPLE_PERFECT_PATH, perfect_img)

    error_marks: Dict[Tuple[int, int], str] = {
        (0, 0): "filled",
        (0, 1): "crossed_out",
        (1, 1): "filled",
        (2, 1): "filled",
        (4, 0): "filled",
        (5, 0): "filled",
        (5, 2): "filled",
        (6, 2): "filled",
        (7, 0): "filled_cross",
        (7, 3): "filled",
        (8, 3): "filled",
        (9, 2): "filled",
    }
    error_raw = draw_omr_sheet(sheet_w=1200, sheet_h=1600, margin=60, marks=error_marks)
    error_cam = simulate_camera_capture(error_raw, perspective_strength=0.045, lighting_gradient=True, seed=42)
    cv2.imwrite(config.SAMPLE_ERRORS_PATH, error_cam)

    total_samples = generate_synthetic_dataset()

    print(f"Saved template to: {config.TEMPLATE_PATH}")
    print(f"Saved samples  to: {config.SAMPLES_DIR}")
    print(f"Generated {total_samples} synthetic bubble images in: {config.SYNTHETIC_DIR}")

if __name__ == "__main__":
    main()
