"""Кропы текстовых блоков из translator_ocr/test/*.jpg для оценки ru-trocr."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_DIR = ROOT / "test"
OUT = TEST_DIR / "eval"
CROPS = OUT / "crops"
MANIFEST = OUT / "manifest.jsonl"
GT = OUT / "ground_truth_titles.jsonl"

_TEXT_CATS = {1, 2, 3}  # text, title, list


def _layout_bboxes(image_bgr: np.ndarray) -> list:
    from app.config import Settings, apply_local_model_defaults, get_settings
    from app.io_images import PageArray
    from app.modules.a1_preprocess import preprocess_page
    from app.modules.a2_layout import build_layout_analyzer
    from app.pipeline.types import RegionClass

    settings = apply_local_model_defaults(get_settings())
    settings.layout_backend = "detr"
    page = PageArray(array=image_bgr, page_index=0)
    pre = preprocess_page(page, deskew=False, binarize=False)
    layout = build_layout_analyzer(settings)
    regions = layout.analyze(pre)
    textish = {RegionClass.TEXT, RegionClass.TITLE, RegionClass.LIST, RegionClass.CAPTION}
    boxes = []
    for r in regions:
        if r.cls not in textish:
            continue
        x, y, w, h = r.bbox.x, r.bbox.y, r.bbox.w, r.bbox.h
        boxes.append([x, y, w, h, r.cls.name])
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def _pick_title_crop(image_bgr: np.ndarray, boxes: list) -> tuple[list, str] | None:
    if not boxes:
        return None
    h = image_bgr.shape[0]
    # Предпочитаем TITLE / верхнюю широкую полосу
    title_boxes = [b for b in boxes if b[4] == "TITLE" and b[3] < h * 0.15]
    if title_boxes:
        return title_boxes[0], "title"
    top = [b for b in boxes if b[1] < h * 0.22 and b[2] > image_bgr.shape[1] * 0.35 and 12 < b[3] < h * 0.12]
    if top:
        return min(top, key=lambda b: b[1]), "top_text"
    wide = [
        b
        for b in boxes
        if b[2] > image_bgr.shape[1] * 0.45 and b[3] < h * 0.2 and b[2] > 120
    ]
    if wide:
        return min(wide, key=lambda b: b[1]), "wide_top"
    return boxes[0], "first"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=TEST_DIR)
    args = parser.parse_args()
    images = sorted(args.dir.glob("*.jpg")) + sorted(args.dir.glob("*.png"))
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    CROPS.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        boxes = _layout_bboxes(bgr)
        picked = _pick_title_crop(bgr, boxes)
        if not picked:
            print(f"skip layout {img_path.name}", file=sys.stderr)
            continue
        bbox, kind = picked
        x, y, w, h = bbox[:4]
        crop = bgr[int(y) : int(y + h), int(x) : int(x + w)]
        crop_name = f"{img_path.stem}_{kind}.png"
        cv2.imwrite(str(CROPS / crop_name), crop)
        ref = ""
        if GT.is_file():
            pass  # ground_truth правится вручную рядом с crops
        rows.append(
            {
                "id": img_path.stem,
                "source": "test_scans",
                "page": img_path.name,
                "file": f"crops/{crop_name}",
                "lang": "ru",
                "ref": ref,
                "bbox": bbox[:4],
                "pick": kind,
            }
        )

    with MANIFEST.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not GT.is_file():
        GT.write_text("", encoding="utf-8")
    print(f"pages={len(rows)} -> {MANIFEST}")
    print(f"fill refs in {GT} (сверка по test/eval/crops/)")


if __name__ == "__main__":
    main()