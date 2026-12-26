from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.types import PageArray


def preprocess_page(page: PageArray, *, deskew: bool = True, binarize: bool = True) -> PageArray:
    """A1: шум, контраст, наклон. Бинаризация нужна скану; детекторам вёрстки она мешает."""
    bgr = page.array.copy()

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    if deskew:
        gray = _deskew(gray)

    if not binarize:
        out_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return PageArray(out_bgr, page_index=page.page_index)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    out_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    return PageArray(out_bgr, page_index=page.page_index)


def _deskew(gray: np.ndarray) -> np.ndarray:
    inv = 255 - gray
    coords = np.column_stack(np.where(inv > 0))
    if coords.size < 100:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.3 or abs(angle) > 12:
        return gray
    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def crop_bbox(page: PageArray, x: int, y: int, w: int, h: int) -> np.ndarray:
    h_max, w_max = page.array.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w_max, x + w)
    y2 = min(h_max, y + h)
    return page.array[y1:y2, x1:x2].copy()