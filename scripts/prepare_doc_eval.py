"""Подготовить data/eval/doc_pages: кропы строк + manifest для ручной разметки ref."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PUBLAYNET = ROOT / "data" / "datasets" / "publaynet" / "export" / "validation"
OUT_DIR = ROOT / "data" / "eval" / "doc_pages"
CROPS = OUT_DIR / "crops"
MANIFEST = OUT_DIR / "manifest.jsonl"

# PubLayNet category_id → имя
_TEXT_CATS = {1, 2, 3}  # Text, Title, List


def _load_publaynet_index() -> dict[str, list]:
    ann_path = PUBLAYNET / "annotations.jsonl"
    by_file: dict[str, list] = {}
    with ann_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            by_file[row["file_name"]] = row.get("annotations") or []
    return by_file


def _crop_save(image_bgr: np.ndarray, bbox: list, dest: Path) -> None:
    x, y, w, h = bbox
    x2, y2 = int(x + w), int(y + h)
    x, y = max(0, int(x)), max(0, int(y))
    crop = image_bgr[y:y2, x:x2]
    if crop.size == 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), crop)


_TROCR = {}


def _draft_ocr(crop_bgr: np.ndarray, lang: str) -> str:
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    model_dir = (
        ROOT / "models" / "ru-trocr"
        if lang == "ru"
        else ROOT / "models" / "hf_pretrained" / "trocr-base-printed"
    )
    key = (lang, str(model_dir))
    if key not in _TROCR:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        proc = TrOCRProcessor.from_pretrained(model_dir)
        model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
        model.eval()
        _TROCR[key] = (proc, model, device)
    proc, model, device = _TROCR[key]
    rgb = crop_bgr[:, :, ::-1]
    pil = Image.fromarray(rgb)
    pixels = proc(pil, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        ids = model.generate(pixels, max_new_tokens=256)
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def prepare_publaynet(page_ids: list[str], max_lines: int, lang: str, draft: bool) -> int:
    index = _load_publaynet_index()
    rows: list[dict] = []
    for page_id in page_ids:
        file_name = f"{page_id}.jpg" if not page_id.endswith(".jpg") else page_id
        img_path = PUBLAYNET / file_name
        if not img_path.is_file():
            print(f"skip missing {img_path}", file=sys.stderr)
            continue
        anns = index.get(file_name, [])
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            continue
        h, w = image_bgr.shape[:2]
        text_boxes = [
            a for a in anns if int(a.get("category_id", 0)) in _TEXT_CATS and a.get("bbox")
        ]
        text_boxes.sort(key=lambda a: (a["bbox"][1], a["bbox"][0]))
        for i, ann in enumerate(text_boxes):
            if len(rows) >= max_lines:
                break
            bx, by, bw, bh = ann["bbox"]
            if bw < 80 or bh < 12 or bh > 48:
                continue
            crop_rel = f"crops/{Path(file_name).stem}_{i:03d}.png"
            crop_path = OUT_DIR / crop_rel
            _crop_save(image_bgr, ann["bbox"], crop_path)
            ref_draft = ""
            if draft:
                crop_bgr = cv2.imread(str(crop_path))
                if crop_bgr is not None:
                    ref_draft = _draft_ocr(crop_bgr, lang)
            rows.append(
                {
                    "id": f"{Path(file_name).stem}_{i:03d}",
                    "source": "publaynet",
                    "page": file_name,
                    "file": crop_rel,
                    "lang": lang,
                    "ref": "",
                    "ref_draft": ref_draft,
                    "bbox": ann["bbox"],
                }
            )
        if len(rows) >= max_lines:
            break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} lines -> {MANIFEST}")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["publaynet"], default="publaynet")
    parser.add_argument(
        "--page-ids",
        default="409598,410520",
        help="ID страниц PubLayNet validation (без .jpg)",
    )
    parser.add_argument("--max-lines", type=int, default=25)
    parser.add_argument("--lang", default="en", choices=["en", "ru"])
    parser.add_argument(
        "--draft",
        action="store_true",
        help="Заполнить ref_draft через TrOCR (ref вручную проверить!)",
    )
    args = parser.parse_args()
    page_ids = [p.strip() for p in args.page_ids.split(",") if p.strip()]
    if args.source == "publaynet":
        prepare_publaynet(page_ids, args.max_lines, args.lang, args.draft)


if __name__ == "__main__":
    main()