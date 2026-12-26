"""Проверка выбора языка (auto) без полного пайплайна."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import apply_local_model_defaults, get_settings
from app.io_images import load_image_path
from app.modules.a1_preprocess import preprocess_page
from app.modules.a3_text import build_text_recognizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--hint", default="auto", help="ru | en | auto")
    args = parser.parse_args()

    settings = apply_local_model_defaults(get_settings())
    page = preprocess_page(load_image_path(args.image))
    rec = build_text_recognizer(settings)
    lang = rec.detect_page_language(page, hint=args.hint)
    print({"hint": args.hint, "resolved": lang, "backend": settings.text_backend})


if __name__ == "__main__":
    main()