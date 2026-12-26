"""CER на synthetic_ru/val для ru-trocr vs EasyOCR (baseline)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "datasets" / "synthetic_ru"
sys.path.insert(0, str(ROOT / "scripts"))
from finetune_trocr_ru import evaluate_cer, load_val_rows, _levenshtein  # noqa: E402

from PIL import Image


def cer_easyocr(rows: list) -> dict:
    import easyocr  # lazy

    reader = easyocr.Reader(["ru", "en"], gpu=False)
    cer_sum = 0.0
    exact = 0
    for row in rows:
        path = str(DATA / row["file"])
        parts = reader.readtext(path, detail=0, paragraph=True)
        pred = " ".join(parts).strip() if parts else ""
        ref = row["text"].strip()
        dist = _levenshtein(pred, ref)
        cer_sum += (dist / len(ref)) if ref else (0.0 if not pred else 1.0)
        if pred == ref:
            exact += 1
    n = len(rows) or 1
    return {"n": len(rows), "cer": cer_sum / n, "exact": exact, "engine": "easyocr"}


def main() -> None:
    import argparse
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--skip-trocr", action="store_true")
    args = parser.parse_args()
    rows = load_val_rows(args.limit)

    out = {"subset": f"synthetic_ru val, n={len(rows)}", "rows": []}

    if not args.skip_trocr:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_dir = ROOT / "models" / "ru-trocr"
        processor = TrOCRProcessor.from_pretrained(model_dir)
        model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
        trocr = evaluate_cer(model, processor, device, rows)
        trocr["engine"] = "ru-trocr (TrOCR fine-tuned)"
        out["trocr"] = trocr
        print("ru-trocr:", trocr)

    print("EasyOCR...", flush=True)
    easy = cer_easyocr(rows)
    out["easyocr"] = easy
    print("easyocr:", easy)

    out_path = ROOT / "data" / "eval" / "baseline_synthetic_ru.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()