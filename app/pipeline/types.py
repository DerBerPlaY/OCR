from __future__ import annotations

from enum import Enum
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field


class RegionClass(str, Enum):
    TEXT = "text"
    TITLE = "title"
    FORMULA = "formula"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    LIST = "list"
    UNKNOWN = "unknown"


class BBox(BaseModel):
    x: int
    y: int
    w: int
    h: int

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h

    def to_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


class LayoutRegion(BaseModel):
    region_id: str
    cls: RegionClass
    bbox: BBox
    confidence: float = 1.0
    reading_order: int = 0


class TextBlock(BaseModel):
    region_id: str
    cls: RegionClass
    bbox: BBox
    text: str = ""
    confidence: float = 0.0


class FormulaBlock(BaseModel):
    region_id: str
    bbox: BBox
    latex: str = ""
    confidence: float = 0.0


class TableBlock(BaseModel):
    region_id: str
    bbox: BBox
    latex: str = ""
    teds_score: Optional[float] = None


class FigureBlock(BaseModel):
    region_id: str
    bbox: BBox
    asset_id: Optional[str] = None
    mime: str = "image/png"


class PageResult(BaseModel):
    page_index: int
    width: int
    height: int
    ocr_language: Optional[str] = None
    regions: list[LayoutRegion] = Field(default_factory=list)
    text_blocks: list[TextBlock] = Field(default_factory=list)
    formula_blocks: list[FormulaBlock] = Field(default_factory=list)
    table_blocks: list[TableBlock] = Field(default_factory=list)
    figure_blocks: list[FigureBlock] = Field(default_factory=list)


class DocumentResult(BaseModel):
    source_lang: str = "ru"
    page_count: int = 0
    pages: list[PageResult] = Field(default_factory=list)
    assets: list[dict[str, Any]] = Field(default_factory=list)
    latex_source: str = ""
    processing_time_ms: int = 0


class SnippetResult(BaseModel):
    status: str = "ok"
    text: str = ""
    language: str = "ru"
    confidence: float = 0.0
    blocks: list[dict[str, Any]] = Field(default_factory=list)
    processing_time_ms: int = 0


class PageArray:
    """Обёртка над BGR uint8 изображением страницы."""

    __slots__ = ("array", "page_index")

    def __init__(self, array: np.ndarray, page_index: int = 0) -> None:
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Ожидается BGR изображение HxWx3")
        self.array = array
        self.page_index = page_index

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])