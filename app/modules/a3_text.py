from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from app.config import Settings, get_settings
from app.modules.a1_preprocess import crop_bbox
from app.modules.language import LangCode, pick_language_from_probe, score_text_for_language
from app.pipeline.types import PageArray, RegionClass, TextBlock

_trocr_cache: Dict[str, "TrOCRRecognizer"] = {}
_easyocr_cache: Dict[str, "EasyOCRRecognizer"] = {}


def split_line_crops(crop_bgr: np.ndarray, *, min_line_h: int = 10) -> list[np.ndarray]:
    """Горизонтальная проекция — отдельные строки для line-level OCR."""
    h, w = crop_bgr.shape[:2]
    if h <= 56 or h < w * 0.1:
        return [crop_bgr]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    proj = bw.sum(axis=1)
    peak = int(proj.max()) if proj.size else 0
    if peak < w:
        return [crop_bgr]
    gap_thresh = max(2, int(peak * 0.04))
    lines: list[tuple[int, int]] = []
    in_line = False
    y0 = 0
    for y, val in enumerate(proj):
        if val >= gap_thresh:
            if not in_line:
                y0 = y
                in_line = True
        elif in_line:
            if y - y0 >= min_line_h:
                lines.append((y0, y))
            in_line = False
    if in_line and h - y0 >= min_line_h:
        lines.append((y0, h))
    if len(lines) <= 1:
        return [crop_bgr]
    pad = 2
    crops: list[np.ndarray] = []
    for y1, y2 in lines:
        y1p = max(0, y1 - pad)
        y2p = min(h, y2 + pad)
        crops.append(crop_bgr[y1p:y2p, :].copy())
    return crops


class TextRecognizer(ABC):
    lang: str

    @abstractmethod
    def recognize_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        raise NotImplementedError


class StubTextRecognizer(TextRecognizer):
    def __init__(self, lang: str) -> None:
        self.lang = lang

    def recognize_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        h, w = crop_bgr.shape[:2]
        if self.lang == "ru":
            msg = f"[заглушка OCR ru; кроп {w}x{h}]"
        else:
            msg = f"[stub OCR en; crop {w}x{h}]"
        return msg, 0.0


class EasyOCRRecognizer(TextRecognizer):
    def __init__(self, device: str, *, lang: str) -> None:
        import easyocr
        import torch

        self.lang = lang
        use_gpu = device == "cuda" and torch.cuda.is_available()
        langs = ["ru", "en"] if lang == "ru" else ["en"]
        print(f"EasyOCR [{lang}] langs={langs} (gpu={use_gpu})", flush=True)
        self._reader = easyocr.Reader(langs, gpu=use_gpu)

    def recognize_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        parts = self._reader.readtext(crop_bgr, detail=0, paragraph=True)
        text = "\n".join(p.strip() for p in parts if p and p.strip()).strip()
        if not text and parts:
            text = " ".join(parts).strip()
        conf = min(0.99, 0.5 + 0.45 * score_text_for_language(text, self.lang))  # type: ignore[arg-type]
        return text, conf


def _get_easyocr(device: str, lang: str) -> EasyOCRRecognizer:
    key = f"{lang}::{device}"
    if key not in _easyocr_cache:
        _easyocr_cache[key] = EasyOCRRecognizer(device, lang=lang)
    return _easyocr_cache[key]


class TrOCRRecognizer(TextRecognizer):
    def __init__(self, model_id: str, device: str, *, lang: str) -> None:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        import torch

        self.lang = lang
        self._model_id = model_id
        self._device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        print(f"TrOCR [{lang}] {model_id} ({self._device})", flush=True)
        self._processor = TrOCRProcessor.from_pretrained(model_id)
        self._model = VisionEncoderDecoderModel.from_pretrained(model_id).to(self._device)
        self._model.eval()

    def recognize_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        import torch

        rgb = crop_bgr[:, :, ::-1]
        pil = Image.fromarray(rgb)
        inputs = self._processor(pil, return_tensors="pt").pixel_values.to(self._device)
        with torch.no_grad():
            ids = self._model.generate(inputs, max_new_tokens=256)
        text = self._processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        conf = min(0.99, 0.55 + 0.4 * score_text_for_language(text, self.lang))  # type: ignore[arg-type]
        return text, conf


def _get_trocr(model_id: str, device: str, lang: str) -> TrOCRRecognizer:
    key = f"{lang}::{model_id}::{device}"
    if key not in _trocr_cache:
        _trocr_cache[key] = TrOCRRecognizer(model_id, device, lang=lang)
    return _trocr_cache[key]


def _model_id_for_lang(lang: str, settings: Settings) -> str:
    custom = settings.custom_model_path_ru if lang == "ru" else settings.custom_model_path_en
    if custom:
        return custom
    if lang == "ru":
        return settings.trocr_model_ru
    return settings.trocr_model_en


def build_lang_recognizer(lang: str, settings: Optional[Settings] = None) -> TextRecognizer:
    settings = settings or get_settings()
    backend = settings.text_backend.lower()
    model_id = _model_id_for_lang(lang, settings)
    has_custom = bool(
        settings.custom_model_path_ru if lang == "ru" else settings.custom_model_path_en
    )
    if backend == "stub" and not has_custom:
        return StubTextRecognizer(lang)
    if backend == "easyocr":
        return _get_easyocr(settings.device, lang)
    if backend in ("trocr", "custom") or has_custom:
        return _get_trocr(model_id, settings.device, lang)
    raise ValueError(f"Неизвестный text_backend: {settings.text_backend}")


class MultiLangTextRecognizer:
    """Маршрутизация RU/EN; режим auto — зондирование обеими моделями.

    Слоты создаются при первом обращении, чтобы сниппет на одном языке
    не грузил вторую копию TrOCR.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._slots: Dict[str, TextRecognizer] = {}

    def slot(self, lang: LangCode) -> TextRecognizer:
        if lang not in self._slots:
            self._slots[lang] = build_lang_recognizer(lang, self.settings)
        return self._slots[lang]

    def _probe_crop(self, page: PageArray) -> np.ndarray:
        gray = cv2.cvtColor(page.array, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        max_side = max(h, w)
        scale = 1.0
        if max_side > 640:
            scale = 640.0 / max_side
        if scale < 1.0:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def detect_page_language(self, page: PageArray, *, hint: str = "auto") -> LangCode:
        from app.modules.language import normalize_language_hint

        norm = normalize_language_hint(hint, default=self.settings.language_default)
        if norm in ("ru", "en"):
            return norm  # type: ignore[return-value]

        has_custom = bool(self.settings.custom_model_path_ru or self.settings.custom_model_path_en)
        if self.settings.text_backend == "stub" and not has_custom:
            return self.settings.language_default  # type: ignore[return-value]

        probe = self._probe_crop(page)
        text_ru, _ = self.slot("ru").recognize_crop(probe)
        text_en, _ = self.slot("en").recognize_crop(probe)
        return pick_language_from_probe(
            text_ru,
            text_en,
            default=self.settings.language_default,  # type: ignore[arg-type]
        )

    def recognize_crop(self, crop_bgr: np.ndarray, language: LangCode) -> Tuple[str, float]:
        rec = self.slot(language)
        crops = split_line_crops(crop_bgr) if self.settings.text_line_split else [crop_bgr]
        if len(crops) == 1:
            text, conf = rec.recognize_crop(crop_bgr)
        else:
            lines: list[str] = []
            confs: list[float] = []
            for line_crop in crops:
                t, c = rec.recognize_crop(line_crop)
                if t.strip():
                    lines.append(t.strip())
                    confs.append(c)
            text = "\n".join(lines)
            conf = sum(confs) / len(confs) if confs else 0.0
        alt_lang: LangCode = "en" if language == "ru" else "ru"
        if self.settings.auto_refine_per_crop and score_text_for_language(text, language) < 0.35:
            alt_text, alt_conf = self.slot(alt_lang).recognize_crop(crop_bgr)
            if score_text_for_language(alt_text, alt_lang) > score_text_for_language(text, language) + 0.2:
                return alt_text, alt_conf
        return text, conf


def build_text_recognizer(settings: Optional[Settings] = None) -> MultiLangTextRecognizer:
    return MultiLangTextRecognizer(settings)


def recognize_text_regions(
    page: PageArray,
    regions: list,
    *,
    language: str,
    text_classes: tuple[str, ...],
    recognizer: Optional[MultiLangTextRecognizer] = None,
) -> tuple[list[TextBlock], LangCode]:
    recognizer = recognizer or build_text_recognizer()
    resolved = recognizer.detect_page_language(page, hint=language)

    allowed: set[RegionClass] = set()
    for c in text_classes:
        try:
            allowed.add(RegionClass(c))
        except ValueError:
            continue
    if not allowed:
        allowed = {RegionClass.TEXT, RegionClass.TITLE, RegionClass.LIST}

    blocks: list[TextBlock] = []
    for region in sorted(regions, key=lambda r: r.reading_order):
        if region.cls not in allowed:
            continue
        b = region.bbox
        crop = crop_bbox(page, b.x, b.y, b.w, b.h)
        if crop.size == 0:
            continue
        text, conf = recognizer.recognize_crop(crop, resolved)
        blocks.append(
            TextBlock(
                region_id=region.region_id or f"t_{uuid4().hex[:8]}",
                cls=region.cls,
                bbox=b,
                text=text,
                confidence=conf,
            )
        )
    return blocks, resolved


def merge_blocks_to_snippet_text(blocks: list[TextBlock]) -> str:
    chunks = [b.text.strip() for b in blocks if b.text.strip()]
    return "\n\n".join(chunks)