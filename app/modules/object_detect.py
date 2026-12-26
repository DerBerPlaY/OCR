"""Общий прогон DETR-детекторов (вёрстка и TATR)."""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from app.pipeline.types import BBox

_CACHE: Dict[Tuple[str, str], tuple] = {}


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def load_object_detector(model_path: str, device: str):
    key = (model_path, device)
    if key not in _CACHE:
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        import warnings

        warnings.filterwarnings(
            "ignore",
            message=".*copying from a non-meta parameter.*",
        )
        processor = AutoImageProcessor.from_pretrained(model_path)
        model = AutoModelForObjectDetection.from_pretrained(
            model_path,
            low_cpu_mem_usage=False,
        )
        model.to(device)
        model.eval()
        print(f"detector {model_path} ({device})", flush=True)
        _CACHE[key] = (processor, model)
    return _CACHE[key]


def detect_objects(
    image_bgr: np.ndarray,
    model_path: str,
    device: str,
    threshold: float,
) -> list[tuple[str, float, BBox]]:
    processor, model = load_object_detector(model_path, device)
    pil = bgr_to_pil(image_bgr)
    inputs = processor(images=pil, return_tensors="pt")
    inputs = {name: value.to(device) for name, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    target = torch.tensor([[pil.height, pil.width]])
    processed = processor.post_process_object_detection(
        outputs,
        threshold=threshold,
        target_sizes=target,
    )[0]
    id2label = model.config.id2label
    height, width = image_bgr.shape[:2]
    found: list[tuple[str, float, BBox]] = []
    for score, label, box in zip(processed["scores"], processed["labels"], processed["boxes"]):
        raw = id2label.get(int(label), id2label.get(str(int(label)), ""))
        name = str(raw).strip()
        if not name or name.lower() in {"n/a", "no object"}:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))
        found.append((name, float(score), BBox(x=x1, y=y1, w=x2 - x1, h=y2 - y1)))
    return found
