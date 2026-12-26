"""CLI: одна страница (файл) → LaTeX + JSON в stdout / файл."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.io_images import load_image_path
from app.io_latex_assets import export_document_assets
from app.modules.a7_assemble import assemble_latex, document_to_json
from app.pipeline import DigitizationPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Страница → LaTeX (A1–A7)")
    parser.add_argument("image", type=Path, help="PNG/JPG страницы")
    parser.add_argument("--lang", default="ru", help="source_lang")
    parser.add_argument("--out-tex", type=Path, help="куда сохранить .tex")
    parser.add_argument("--out-json", type=Path, help="куда сохранить JSON")
    args = parser.parse_args()

    page = load_image_path(args.image)
    page.page_index = 0
    pipe = DigitizationPipeline()
    doc = pipe.run([page], source_lang=args.lang)
    tex = assemble_latex(doc, args.lang)
    payload = document_to_json(doc)

    if args.out_tex:
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(tex, encoding="utf-8")
        figs = export_document_assets(doc, args.out_tex.parent)
        if figs:
            print(f"Figures: {len(figs)} png -> {args.out_tex.parent}", file=sys.stderr)
        print(f"LaTeX: {args.out_tex}", file=sys.stderr)
    else:
        print(tex)

    if args.out_json:
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON: {args.out_json}", file=sys.stderr)


if __name__ == "__main__":
    main()