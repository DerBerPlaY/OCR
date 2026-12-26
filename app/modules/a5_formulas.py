"""A5: формулы через тот же UniMERNet, что и scripts/eval_unimer_em.py."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from app.config import Settings, get_settings
from app.modules.a1_preprocess import crop_bbox
from app.modules.latex_formula import polish_formula_latex
from app.pipeline.types import FormulaBlock, LayoutRegion, PageArray, RegionClass

_RECOGNIZERS: dict = {}


def recognize_formulas(
    page: PageArray,
    regions: list[LayoutRegion],
    settings: Optional[Settings] = None,
) -> list[FormulaBlock]:
    settings = settings or get_settings()
    formulas = [region for region in regions if region.cls == RegionClass.FORMULA]
    if settings.formula_backend.lower() != "unimernet" or not settings.formula_model:
        return [_stub_formula(region) for region in formulas]

    recognizer = _recognizer_for(settings)
    blocks: list[FormulaBlock] = []
    for region in formulas:
        box = region.bbox
        crop = crop_bbox(page, box.x, box.y, box.w, box.h)
        if crop.size == 0:
            latex = ""
            confidence = 0.0
        else:
            raw = recognizer.predict_pil(_bgr_to_pil(crop)).strip()
            latex = polish_formula_latex(raw) if settings.formula_polish else raw
            confidence = region.confidence if latex else 0.0
        blocks.append(
            FormulaBlock(
                region_id=region.region_id,
                bbox=region.bbox,
                latex=latex,
                confidence=confidence,
            )
        )
    return blocks


def _stub_formula(region: LayoutRegion) -> FormulaBlock:
    return FormulaBlock(
        region_id=region.region_id,
        bbox=region.bbox,
        latex="% TODO: UniMERNet\nE=mc^2",
        confidence=0.0,
    )


def _recognizer_for(settings: Settings):
    device = _device(settings)
    key = (str(Path(settings.formula_model)), device)
    recognizer = _RECOGNIZERS.get(key)
    if recognizer is None:
        from app.modules.unimernet_infer import UniMERNetRecognizer

        recognizer = UniMERNetRecognizer(Path(settings.formula_model), device=device)
        _RECOGNIZERS[key] = recognizer
    return recognizer


def _device(settings: Settings) -> str:
    device = settings.device
    if device != "cuda":
        return device
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
    except Exception:
        return "cpu"
    return device


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return Image.fromarray(rgb)
