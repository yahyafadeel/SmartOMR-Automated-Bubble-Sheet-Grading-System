import os
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from src.preprocess import extract_ink_channel

def _extract_patch(
    img: np.ndarray,
    cx: int,
    cy: int,
    size: int = config.ROI_SIZE,
    border_val: int = 255,
) -> np.ndarray:
    half = size // 2
    h, w = img.shape[:2]
    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + size, y0 + size

    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - w)
    pad_bottom = max(0, y1 - h)

    if any((pad_left, pad_top, pad_right, pad_bottom)):
        padded = cv2.copyMakeBorder(
            img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=border_val
        )
        return padded[y0 + pad_top : y1 + pad_top, x0 + pad_left : x1 + pad_left].copy()

    return img[y0:y1, x0:x1].copy()

def segment_bubbles(
    warped_bgr: np.ndarray,
    roi_size: int = config.ROI_SIZE,
) -> Tuple[List[List[Dict]], np.ndarray]:
    if warped_bgr is None or warped_bgr.size == 0:
        raise ValueError("Cannot segment bubbles from an empty warped image.")

    ink_gray = extract_ink_channel(warped_bgr)

    h, w = ink_gray.shape[:2]
    if (w, h) != (config.WARPED_WIDTH, config.WARPED_HEIGHT):
        ink_gray = cv2.resize(
            ink_gray, (config.WARPED_WIDTH, config.WARPED_HEIGHT), interpolation=cv2.INTER_AREA
        )

    blurred = cv2.GaussianBlur(ink_gray, (3, 3), 0)

    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=config.ADAPTIVE_BLOCK_SIZE,
        C=config.ADAPTIVE_C,
    )

    k = config.MORPH_KERNEL_SIZE
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    morph_thresh = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(morph_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_box = config.MIN_BUBBLE_BOX_PX
    max_box = config.MAX_BUBBLE_BOX_PX
    min_area = 0.20 * float(min_box * min_box)

    candidates: List[Tuple[int, int, float]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min_box <= bw <= max_box and min_box <= bh <= max_box:
            aspect = bw / float(bh)
            if config.MIN_ASPECT_RATIO <= aspect <= config.MAX_ASPECT_RATIO:
                area = float(cv2.contourArea(cnt))
                if area < min_area:
                    continue
                m = cv2.moments(cnt)
                if m["m00"] > 0:
                    cx = int(round(m["m10"] / m["m00"]))
                    cy = int(round(m["m01"] / m["m00"]))
                    candidates.append((cx, cy, area))

    norm_grid = config.get_normalized_bubble_centers()
    bubble_grid: List[List[Dict]] = []
    search_radius_sq = config.CONTOUR_SEARCH_RADIUS_PX ** 2

    for q_idx in range(config.NUM_QUESTIONS):
        row_items: List[Dict] = []
        for c_idx in range(len(config.OPTIONS)):
            nx, ny = norm_grid[q_idx][c_idx]
            gx = int(round(nx * config.WARPED_WIDTH))
            gy = int(round(ny * config.WARPED_HEIGHT))

            best_center = (gx, gy)
            best_score = -1.0
            for ccx, ccy, area in candidates:
                dist_sq = (ccx - gx) ** 2 + (ccy - gy) ** 2
                if dist_sq < search_radius_sq:
                    score = area / (1.0 + dist_sq)
                    if score > best_score:
                        best_score = score
                        best_center = (ccx, ccy)

            rx, ry = best_center
            gray_roi = _extract_patch(ink_gray, rx, ry, size=roi_size, border_val=255)
            thresh_roi = _extract_patch(morph_thresh, rx, ry, size=roi_size, border_val=0)

            row_items.append(
                {
                    "question": q_idx + 1,
                    "option": config.OPTIONS[c_idx],
                    "center": (rx, ry),
                    "gray_roi": gray_roi,
                    "thresh_roi": thresh_roi,
                }
            )
        bubble_grid.append(row_items)

    return bubble_grid, morph_thresh
