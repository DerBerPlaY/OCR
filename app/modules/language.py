from __future__ import annotations

import re
from typing import Literal, Optional

LangCode = Literal["ru", "en"]

_CYR_RE = re.compile(r"[\u0400-\u04FF]")
_LAT_RE = re.compile(r"[A-Za-z]")


def normalize_language_hint(hint: Optional[str], *, default: str = "ru") -> str:
    h = (hint or default).strip().lower()
    if h in ("ru", "en", "auto"):
        return h
    if h in ("rus", "russian", "ru-ru"):
        return "ru"
    if h in ("eng", "english", "en-us", "en-gb"):
        return "en"
    return default


def score_text_for_language(text: str, lang: LangCode) -> float:
    if not text or not text.strip():
        return 0.0
    cyr = len(_CYR_RE.findall(text))
    lat = len(_LAT_RE.findall(text))
    total = cyr + lat
    if total == 0:
        return 0.05
    if lang == "ru":
        return cyr / total + 0.05 * (cyr > 0)
    return lat / total + 0.05 * (lat > 0)


def pick_language_from_probe(probe_ru: str, probe_en: str, *, default: LangCode = "ru") -> LangCode:
    score_ru = score_text_for_language(probe_ru, "ru")
    score_en = score_text_for_language(probe_en, "en")
    if score_ru > score_en + 0.08:
        return "ru"
    if score_en > score_ru + 0.08:
        return "en"
    return default