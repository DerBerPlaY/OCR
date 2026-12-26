from __future__ import annotations

import base64
from io import BytesIO
from uuid import uuid4

import cv2
from PIL import Image

from app.modules.a1_preprocess import crop_bbox
from app.pipeline.types import FigureBlock, LayoutRegion, PageArray, RegionClass


def _encode_png_bgr(crop: "np.ndarray") -> str:
    import numpy as np

    arr = crop
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    buf = BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_figures(
    page: PageArray,
    regions: list[LayoutRegion],
) -> tuple[list[FigureBlock], list[dict]]:
    figures: list[FigureBlock] = []
    assets: list[dict] = []
    for region in regions:
        if region.cls not in (RegionClass.FIGURE, RegionClass.TABLE):
            continue
        if region.cls == RegionClass.TABLE:
            continue
        b = region.bbox
        crop = crop_bbox(page, b.x, b.y, b.w, b.h)
        if crop.size == 0:
            continue
        asset_id = f"fig_{uuid4().hex[:10]}"
        crop = _whiten_background(crop)
        figures.append(
            FigureBlock(
                region_id=region.region_id,
                bbox=b,
                asset_id=asset_id,
            )
        )
        assets.append(
            {
                "id": asset_id,
                "mime": "image/png",
                "base64": _encode_png_bgr(crop),
            }
        )
    return figures, assets


def _whiten_background(bgr: "np.ndarray") -> "np.ndarray":
    import numpy as np

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white = np.full_like(bgr, 255)
    out = white.copy()
    out[mask == 0] = bgr[mask == 0]
    return out