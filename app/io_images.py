from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image

from app.pipeline.types import PageArray


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_image_path(path: Union[str, Path]) -> PageArray:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        raise NotImplementedError("PDF пока не поддерживается; используйте PNG/JPG")
    pil = Image.open(path)
    return PageArray(_pil_to_bgr(pil))


def load_image_base64(data: str) -> PageArray:
    raw = data.strip()
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    blob = base64.b64decode(raw)
    pil = Image.open(BytesIO(blob))
    return PageArray(_pil_to_bgr(pil))


def load_pages_base64(pages: list[str]) -> list[PageArray]:
    out: list[PageArray] = []
    for i, blob in enumerate(pages):
        page = load_image_base64(blob)
        page.page_index = i
        out.append(page)
    return out