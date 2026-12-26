"""A4: структура таблицы через Table Transformer (TATR) и OCR ячеек."""
from __future__ import annotations

from typing import Optional

import numpy as np

from app.config import Settings, get_settings
from app.modules.a1_preprocess import crop_bbox
from app.modules.a7_assemble import _tex_escape
from app.pipeline.types import BBox, LayoutRegion, PageArray, RegionClass, TableBlock

_ROW_LABELS = {"table row", "table column header", "table projected row header"}
_COL_LABELS = {"table column"}


def recognize_tables(
    page: PageArray,
    regions: list[LayoutRegion],
    *,
    settings: Optional[Settings] = None,
    recognizer=None,
    language: str = "en",
) -> list[TableBlock]:
    settings = settings or get_settings()
    tables = [region for region in regions if region.cls == RegionClass.TABLE]
    if settings.table_backend.lower() != "tatr":
        return [_stub_table(region) for region in tables]

    device = _device(settings)
    if not tables and settings.table_detection_model:
        tables = _detect_tables(page, settings, device)
    blocks: list[TableBlock] = []
    for region in tables:
        latex = _structure_to_latex(
            page,
            region.bbox,
            settings,
            device,
            recognizer,
            language,
        )
        blocks.append(
            TableBlock(
                region_id=region.region_id,
                bbox=region.bbox,
                latex=latex,
                teds_score=None,
            )
        )
    return blocks


def _stub_table(region: LayoutRegion) -> TableBlock:
    return TableBlock(
        region_id=region.region_id,
        bbox=region.bbox,
        latex="% TODO: TATR (Table Transformer)\n\\begin{tabular}{c}\n...\n\\end{tabular}",
    )


def _device(settings: Settings) -> str:
    device = settings.device
    try:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            return "cpu"
    except Exception:
        return "cpu"
    return device


def _detect_tables(page: PageArray, settings: Settings, device: str) -> list[LayoutRegion]:
    from uuid import uuid4

    from app.modules.object_detect import detect_objects

    found = detect_objects(
        page.array,
        settings.table_detection_model,
        device,
        settings.table_score_threshold,
    )
    regions: list[LayoutRegion] = []
    for name, score, bbox in found:
        if "table" not in name.lower():
            continue
        regions.append(
            LayoutRegion(
                region_id=f"tbl_{uuid4().hex[:8]}",
                cls=RegionClass.TABLE,
                bbox=bbox,
                confidence=round(score, 4),
            )
        )
    return regions


def _structure_to_latex(
    page: PageArray,
    bbox: BBox,
    settings: Settings,
    device: str,
    recognizer,
    language: str,
) -> str:
    from app.modules.object_detect import detect_objects

    pad = 8
    x = max(0, bbox.x - pad)
    y = max(0, bbox.y - pad)
    crop = crop_bbox(page, x, y, bbox.w + 2 * pad, bbox.h + 2 * pad)
    if crop.size == 0:
        return "% empty table crop"
    objects = detect_objects(
        crop,
        settings.table_structure_model,
        device,
        settings.table_score_threshold,
    )
    rows = _dedupe(
        [_box_tuple(box) for name, _score, box in objects if name.lower() in _ROW_LABELS],
        axis=1,
    )
    cols = _dedupe(
        [_box_tuple(box) for name, _score, box in objects if name.lower() in _COL_LABELS],
        axis=0,
    )
    rows.sort(key=lambda item: item[1])
    cols.sort(key=lambda item: item[0])
    if not rows or not cols:
        return (
            "% TATR не нашёл сетку строк и столбцов\n"
            "\\begin{tabular}{c}\n\\end{tabular}"
        )
    grid: list[list[str]] = []
    for row in rows:
        line: list[str] = []
        for col in cols:
            cell = _intersection(row, col)
            if cell is None:
                line.append("")
                continue
            cx, cy, cw, ch = cell
            cell_img = crop[cy : cy + ch, cx : cx + cw]
            line.append(_read_cell(cell_img, recognizer, language))
        grid.append(line)
    return _grid_to_latex(grid)


def _dedupe(boxes: list[tuple[int, int, int, int]], axis: int) -> list[tuple[int, int, int, int]]:
    """Убрать повторные строки или столбцы, которые почти совпадают."""
    ordered = sorted(boxes, key=lambda box: box[axis])
    kept: list[tuple[int, int, int, int]] = []
    for box in ordered:
        if any(_overlap_ratio(box, previous, axis) > 0.5 for previous in kept):
            continue
        kept.append(box)
    return kept


def _overlap_ratio(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
    axis: int,
) -> float:
    if axis == 1:
        a1, a2 = left[1], left[1] + left[3]
        b1, b2 = right[1], right[1] + right[3]
    else:
        a1, a2 = left[0], left[0] + left[2]
        b1, b2 = right[0], right[0] + right[2]
    overlap = max(0, min(a2, b2) - max(a1, b1))
    short = max(1, min(a2 - a1, b2 - b1))
    return overlap / short


def _box_tuple(box: BBox) -> tuple[int, int, int, int]:
    return box.x, box.y, box.w, box.h


def _intersection(
    row: tuple[int, int, int, int],
    col: tuple[int, int, int, int],
) -> Optional[tuple[int, int, int, int]]:
    rx, ry, rw, rh = row
    cx, cy, cw, ch = col
    x1 = max(rx, cx)
    y1 = max(ry, cy)
    x2 = min(rx + rw, cx + cw)
    y2 = min(ry + rh, cy + ch)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2 - x1, y2 - y1


def _read_cell(cell_bgr: np.ndarray, recognizer, language: str) -> str:
    if recognizer is None or cell_bgr.size == 0:
        return ""
    lang = language if language in ("ru", "en") else "en"
    text, _conf = recognizer.recognize_crop(cell_bgr, lang)
    return " ".join(text.split())


def _grid_to_latex(grid: list[list[str]]) -> str:
    width = max(len(row) for row in grid)
    spec = "|" + "|".join("l" for _ in range(width)) + "|"
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\hline"]
    for row in grid:
        padded = row + [""] * (width - len(row))
        body = " & ".join(_tex_escape(cell) for cell in padded)
        lines.append(body + r" \\")
        lines.append("\\hline")
    lines.append("\\end{tabular}")
    return "\n".join(lines)
