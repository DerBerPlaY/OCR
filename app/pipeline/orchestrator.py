from __future__ import annotations

import time
from typing import Optional
from uuid import uuid4

from app.config import Settings, apply_local_model_defaults, get_settings
from app.modules.a1_preprocess import preprocess_page
from app.modules.a2_layout import LayoutAnalyzer, StubLayoutAnalyzer, build_layout_analyzer
from app.modules.a3_text import (
    build_text_recognizer,
    merge_blocks_to_snippet_text,
    recognize_text_regions,
)
from app.modules.a4_tables import recognize_tables
from app.modules.a5_formulas import recognize_formulas
from app.modules.a6_figures import extract_figures
from app.modules.a7_assemble import assemble_latex, document_to_json
from app.pipeline.types import DocumentResult, PageArray, PageResult, RegionClass, SnippetResult

_TEXTISH = {RegionClass.TEXT, RegionClass.TITLE, RegionClass.LIST, RegionClass.CAPTION}


def _has_text_region(regions: list) -> bool:
    return any(region.cls in _TEXTISH for region in regions)


def _use_binarize(settings: Settings) -> bool:
    if settings.layout_backend == "detr":
        return False
    return settings.text_backend.lower() not in ("easyocr",)


class SnippetPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        layout: Optional[LayoutAnalyzer] = None,
    ) -> None:
        self.settings = apply_local_model_defaults(settings or get_settings())
        self.layout = layout or build_layout_analyzer(self.settings)
        self.text = build_text_recognizer(self.settings)

    def run(self, page: PageArray, *, language: str = "ru") -> SnippetResult:
        t0 = time.perf_counter()
        preprocessed = preprocess_page(
            page,
            deskew=True,
            binarize=_use_binarize(self.settings),
        )
        regions = self.layout.analyze(preprocessed)
        if self.settings.layout_backend == "detr" and not _has_text_region(regions):
            regions = StubLayoutAnalyzer().analyze(preprocessed)
        blocks, resolved_lang = recognize_text_regions(
            preprocessed,
            regions,
            language=language,
            text_classes=self.settings.snippet_text_classes,
            recognizer=self.text,
        )
        text = merge_blocks_to_snippet_text(blocks)
        confs = [b.confidence for b in blocks if b.confidence > 0]
        confidence = sum(confs) / len(confs) if confs else 0.0
        elapsed = int((time.perf_counter() - t0) * 1000)
        return SnippetResult(
            status="ok",
            text=text,
            language=resolved_lang,
            confidence=round(confidence, 4),
            blocks=[
                {
                    "text": b.text,
                    "bbox": b.bbox.to_list(),
                    "confidence": b.confidence,
                }
                for b in blocks
            ],
            processing_time_ms=elapsed,
        )


class DigitizationPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        layout: Optional[LayoutAnalyzer] = None,
    ) -> None:
        self.settings = apply_local_model_defaults(settings or get_settings())
        self.layout = layout or build_layout_analyzer(self.settings)
        self.text = build_text_recognizer(self.settings)

    def run(
        self,
        pages: list[PageArray],
        *,
        source_lang: str = "ru",
    ) -> DocumentResult:
        t0 = time.perf_counter()
        page_results: list[PageResult] = []
        all_assets: list[dict] = []
        detected_langs: list[str] = []

        for page in pages:
            preprocessed = preprocess_page(
                page,
                deskew=True,
                binarize=_use_binarize(self.settings),
            )
            regions = self.layout.analyze(preprocessed)
            text_blocks, page_lang = recognize_text_regions(
                preprocessed,
                regions,
                language=source_lang,
                text_classes=("text", "title", "list", "caption"),
                recognizer=self.text,
            )
            detected_langs.append(page_lang)
            formula_blocks = recognize_formulas(
                preprocessed,
                regions,
                settings=self.settings,
            )
            table_blocks = recognize_tables(
                preprocessed,
                regions,
                settings=self.settings,
                recognizer=self.text,
                language=page_lang,
            )
            figure_blocks, assets = extract_figures(preprocessed, regions)
            all_assets.extend(assets)

            page_results.append(
                PageResult(
                    page_index=page.page_index,
                    width=page.width,
                    height=page.height,
                    ocr_language=page_lang,
                    regions=regions,
                    text_blocks=text_blocks,
                    formula_blocks=formula_blocks,
                    table_blocks=table_blocks,
                    figure_blocks=figure_blocks,
                )
            )

        resolved_doc_lang = source_lang
        if source_lang.lower() == "auto" and detected_langs:
            resolved_doc_lang = max(set(detected_langs), key=detected_langs.count)

        doc = DocumentResult(
            source_lang=resolved_doc_lang,
            page_count=len(page_results),
            pages=page_results,
            assets=all_assets,
            processing_time_ms=int((time.perf_counter() - t0) * 1000),
        )
        doc.latex_source = assemble_latex(doc, resolved_doc_lang)
        return doc

    def to_api_response(
        self,
        doc: DocumentResult,
        *,
        request_id: Optional[str] = None,
    ) -> dict:
        rid = request_id or str(uuid4())
        return {
            "status": "ok",
            "document": {
                "source_lang": doc.source_lang,
                "page_count": doc.page_count,
                "latex_source": doc.latex_source,
                "latex_translated": None,
                "json": document_to_json(doc),
                "assets": doc.assets,
            },
            "pipeline": {
                "digitization": {
                    "metrics": {"processing_time_ms": doc.processing_time_ms},
                    "processing_time_ms": doc.processing_time_ms,
                },
                "translate": None,
            },
            "processing_time_ms": doc.processing_time_ms,
            "request_id": rid,
        }