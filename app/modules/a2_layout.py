from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
from uuid import uuid4

from app.config import Settings, get_settings
from app.pipeline.types import BBox, LayoutRegion, PageArray, RegionClass


class LayoutAnalyzer(ABC):
    @abstractmethod
    def analyze(self, page: PageArray) -> list[LayoutRegion]:
        raise NotImplementedError


class StubLayoutAnalyzer(LayoutAnalyzer):
    """Одна текстовая область на всю страницу — для отладки и сниппета."""

    def analyze(self, page: PageArray) -> list[LayoutRegion]:
        return [
            LayoutRegion(
                region_id=f"r_{uuid4().hex[:8]}",
                cls=RegionClass.TEXT,
                bbox=BBox(x=0, y=0, w=page.width, h=page.height),
                confidence=1.0,
                reading_order=0,
            )
        ]


# DocLayNet / PubLayNet имена → классы A2.
_LAYOUT_CLASS = {
    "text": RegionClass.TEXT,
    "page-header": RegionClass.TEXT,
    "page-footer": RegionClass.TEXT,
    "footnote": RegionClass.TEXT,
    "title": RegionClass.TITLE,
    "section-header": RegionClass.TITLE,
    "list-item": RegionClass.LIST,
    "list": RegionClass.LIST,
    "table": RegionClass.TABLE,
    "picture": RegionClass.FIGURE,
    "figure": RegionClass.FIGURE,
    "formula": RegionClass.FORMULA,
    "caption": RegionClass.CAPTION,
}


class DetrLayoutAnalyzer(LayoutAnalyzer):
    """Детектор блоков (Deformable DETR, DocLayNet). Классы совпадают с A2."""

    def __init__(self, model_path: str, device: str, threshold: float) -> None:
        self.model_path = model_path
        self.device = device
        self.threshold = threshold

    def analyze(self, page: PageArray) -> list[LayoutRegion]:
        from app.modules.object_detect import detect_objects

        raw = detect_objects(page.array, self.model_path, self.device, self.threshold)
        regions: list[LayoutRegion] = []
        for name, score, bbox in raw:
            cls = _LAYOUT_CLASS.get(name.lower().replace(" ", "-"))
            if cls is None:
                cls = _LAYOUT_CLASS.get(name.lower())
            if cls is None:
                continue
            regions.append(
                LayoutRegion(
                    region_id=f"r_{uuid4().hex[:8]}",
                    cls=cls,
                    bbox=bbox,
                    confidence=round(score, 4),
                    reading_order=0,
                )
            )
        regions.sort(key=lambda region: (region.bbox.y, region.bbox.x))
        for index, region in enumerate(regions):
            region.reading_order = index
        return regions


def build_layout_analyzer(settings: Optional[Settings] = None) -> LayoutAnalyzer:
    settings = settings or get_settings()
    backend = settings.layout_backend.lower()
    if backend == "stub":
        return StubLayoutAnalyzer()
    if backend == "detr":
        device = settings.device
        try:
            import torch

            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
        except Exception:
            device = "cpu"
        return DetrLayoutAnalyzer(settings.layout_model, device, settings.layout_score_threshold)
    if backend == "layoutlmv3":
        raise NotImplementedError(
            "LayoutLMv3 — классификация токенов, не детектор блоков. Используйте OCR_LAYOUT_BACKEND=detr"
        )
    raise ValueError(f"Неизвестный layout_backend: {backend}")