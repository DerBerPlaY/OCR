"""CLI: сниппет-OCR (A1–A3)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.io_images import load_image_path
from app.pipeline import SnippetPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--lang", default="auto", help="ru | en | auto")
    args = parser.parse_args()

    page = load_image_path(args.image)
    result = SnippetPipeline().run(page, language=args.lang)
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()