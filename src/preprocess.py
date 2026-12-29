import os
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config

def extract_ink_channel(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.copy()
    if config.USE_RED_CHANNEL:
        return image[:, :, 2].copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def order_corner_points(pts: np.ndarray) -> np.ndarray:
    pts_2d = pts.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts_2d.sum(axis=1)
    ordered[0] = pts_2d[np.argmin(s)]
    ordered[2] = pts_2d[np.argmax(s)]

    diff = np.diff(pts_2d, axis=1)
    ordered[1] = pts_2d[np.argmin(diff)]
    ordered[3] = pts_2d[np.argmax(diff)]

    return ordered

def _quad_avg_size(ordered: np.ndarray) -> Tuple[float, float, float]:
    top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
    bot_w = float(np.linalg.norm(ordered[2] - ordered[3]))
    left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
    right_h = float(np.linalg.norm(ordered[2] - ordered[1]))
    avg_w = 0.5 * (top_w + bot_w)
    avg_h = 0.5 * (left_h + right_h)
    return avg_w, avg_h, min(top_w, bot_w, left_h, right_h)

def _border_darkness(gray: np.ndarray, ordered: np.ndarray) -> float:
    h, w = gray.shape[:2]
    pts = ordered.astype(np.float32)
    samples: List[float] = []
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        for t in np.linspace(0.1, 0.9, 15):
            px, py = p1 * (1.0 - t) + p2 * t
            ix, iy = int(round(px)), int(round(py))
            x0, x1 = max(0, ix - 2), min(w, ix + 3)
            y0, y1 = max(0, iy - 2), min(h, iy + 3)
            if x1 > x0 and y1 > y0:
                samples.append(float(np.min(gray[y0:y1, x0:x1])))
    return float(np.median(samples)) if samples else 255.0

def _find_sheet_quad(
    binary_map: np.ndarray,
    gray: np.ndarray,
    min_area: float,
    use_list: bool = True,
) -> Optional[np.ndarray]:
    mode = cv2.RETR_LIST if use_list else cv2.RETR_EXTERNAL
    contours, _ = cv2.findContours(binary_map, mode, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_area = float(gray.shape[0] * gray.shape[1])
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    dark_portrait: List[Tuple[float, np.ndarray]] = []
    any_portrait: List[Tuple[float, np.ndarray]] = []
    other_quads: List[Tuple[float, np.ndarray]] = []

    for cnt in contours[:40]:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            break
        if area > 0.96 * img_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx_quad = None
        for eps_factor in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                approx_quad = approx
                break

        if approx_quad is None:
            continue

        ordered = order_corner_points(approx_quad)
        avg_w, avg_h, min_side = _quad_avg_size(ordered)
        if min_side < 80 or avg_h <= 0:
            continue

        aspect = avg_w / avg_h
        is_dark = _border_darkness(gray, ordered) < 140.0

        if 0.45 <= aspect <= 1.05:
            if is_dark:
                dark_portrait.append((area, approx_quad))
            else:
                any_portrait.append((area, approx_quad))
        else:
            other_quads.append((area, approx_quad))

    if dark_portrait:
        dark_portrait.sort(key=lambda item: item[0], reverse=True)
        return dark_portrait[0][1]
    if any_portrait:
        any_portrait.sort(key=lambda item: item[0], reverse=True)
        return any_portrait[0][1]
    if other_quads:
        other_quads.sort(key=lambda item: item[0], reverse=True)
        return other_quads[0][1]
    return None

def preprocess_and_warp(
    image: np.ndarray,
    target_width: int = config.WARPED_WIDTH,
    target_height: int = config.WARPED_HEIGHT,
) -> Tuple[bool, str, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return False, "Invalid or empty image provided.", None, None, None

    bgr_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()

    img_h, img_w = bgr_img.shape[:2]
    if img_h < 100 or img_w < 100:
        return (
            False,
            "Image resolution is too small. Please capture a clearer photo of the sheet.",
            None,
            None,
            None,
        )

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edged_dilated = cv2.dilate(edged, kernel, iterations=1)

    min_sheet_area = 0.04 * float(img_w * img_h)

    _, otsu_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu_inv = cv2.morphologyEx(otsu_inv, cv2.MORPH_CLOSE, kernel, iterations=1)
    quad = _find_sheet_quad(otsu_inv, gray, min_area=min_sheet_area, use_list=True)

    if quad is None:
        quad = _find_sheet_quad(edged_dilated, gray, min_area=min_sheet_area, use_list=True)

    if quad is None:
        adapt_big = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8
        )
        adapt_big = cv2.morphologyEx(adapt_big, cv2.MORPH_CLOSE, kernel, iterations=1)
        quad = _find_sheet_quad(adapt_big, gray, min_area=min_sheet_area, use_list=True)

    if quad is None:
        adapt_fine = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
        )
        adapt_fine = cv2.morphologyEx(adapt_fine, cv2.MORPH_CLOSE, kernel, iterations=1)
        quad = _find_sheet_quad(adapt_fine, gray, min_area=min_sheet_area, use_list=True)

    if quad is None:
        return (
            False,
            "Could not detect all 4 corners of the OMR outer border. "
            "Ensure the entire black border frame is visible against a contrasting surface.",
            None,
            edged_dilated,
            None,
        )

    ordered_corners = order_corner_points(quad)
    avg_w, avg_h, min_side = _quad_avg_size(ordered_corners)

    if min_side < 80:
        return (
            False,
            "Detected sheet frame is too small or distorted. Please move the camera closer.",
            None,
            edged_dilated,
            ordered_corners,
        )

    if avg_w > avg_h * 1.05:
        return (
            False,
            "Sheet appears to be held sideways (landscape). "
            "Please hold the sheet upright (portrait) facing the camera.",
            None,
            edged_dilated,
            ordered_corners,
        )

    dst_corners = np.array(
        [
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered_corners, dst_corners)
    warped = cv2.warpPerspective(bgr_img, matrix, (target_width, target_height))

    return (
        True,
        f"Sheet border detected and rectified to {target_width}x{target_height}.",
        warped,
        edged_dilated,
        ordered_corners,
    )
