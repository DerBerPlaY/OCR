"""Постобработка LaTeX с выхода UniMERNet перед вставкой в \\[ ... \\]."""
from __future__ import annotations

import re

# Внешние обёртки, если модель их добавила.
_MATH_DELIM_START = re.compile(
    r"^\s*(?:\$\$?|\\\[|\\begin\{(?:equation\*?|displaymath)\})",
    re.IGNORECASE,
)
_MATH_DELIM_END = re.compile(
    r"\s*(?:\$\$?|\\\]|\\end\{(?:equation\*?|displaymath)\})\s*$",
    re.IGNORECASE,
)

_FRAC_SHRUNK = re.compile(r"\\frac(\d)(\d)(?![\d{])")

# HWE: мусорные пробелы внутри химформул (осторожно, только узкий шаблон).
_CHEM_SPACE = re.compile(r"([A-Z])\s+([A-Z])\s*_\{")


def polish_formula_latex(text: str) -> str:
    """Правки для вставки в \\[...\\]: обёртки, \\frac12, без смены \\; / \\ge (ломают EM)."""
    if not text:
        return text
    s = text.strip()
    s = _MATH_DELIM_START.sub("", s)
    s = _MATH_DELIM_END.sub("", s).strip()
    out = s
    out = _FRAC_SHRUNK.sub(r"\\frac{\1}{\2}", out)
    out = _CHEM_SPACE.sub(r"\1\2_{", out)
    return out.strip()