"""CER ru-trocr / EN TrOCR / EasyOCR на test/eval/ground_truth_titles.jsonl."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_doc_pages_cer import _cer_line, _wer  # noqa: E402
from finetune_trocr_ru import _levenshtein  # noqa: E402

MANIFEST = ROOT / "test" / "eval" / "ground_truth_titles.jsonl"
OUT = ROOT / "data" / "eval" / "test_scans_cer.json"
BASE = MANIFEST.parent


def trocr_predict(crop_bgr, lang: str, cache: dict) -> str:
    model_dir = (
        ROOT / "models" / "ru-trocr"
        if lang == "ru"
        else ROOT / "models" / "hf_pretrained" / "trocr-base-printed"
    )
    if lang not in cache:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        proc = TrOCRProcessor.from_pretrained(model_dir)
        model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
        model.eval()
        cache[lang] = (proc, model, device)
    proc, model, device = cache[lang]
    pil = Image.fromarray(crop_bgr[:, :, ::-1])
    pixels = proc(pil, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        ids = model.generate(pixels, max_new_tokens=256)
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def easyocr_predict(crop_bgr, lang: str, reader) -> str:
    langs = ["ru", "en"] if lang == "ru" else ["en"]
    parts = reader.readtext(crop_bgr, detail=0, paragraph=True, decoder="greedy")
    return " ".join(parts).strip() if parts else ""


def main() -> None:
    import easyocr

    reader = easyocr.Reader(["ru", "en"], gpu=torch.cuda.is_available())
    trocr_cache: dict = {}
    rows_in = []
    with MANIFEST.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows_in.append(json.loads(line))

    lines = []
    for row in rows_in:
        ref = (row.get("ref") or "").strip()
        if not ref:
            continue
        lang = row.get("lang", "ru")
        crop = cv2.imread(str(BASE / row["file"]))
        if crop is None:
            continue
        pred_t = trocr_predict(crop, lang, trocr_cache)
        pred_e = easyocr_predict(crop, lang, reader)
        lines.append(
            {
                "id": row["id"],
                "page": row.get("page"),
                "lang": lang,
                "ref": ref,
                "trocr": pred_t,
                "easyocr": pred_e,
                "cer_trocr": _cer_line(ref, pred_t),
                "cer_easyocr": _cer_line(ref, pred_e),
                "wer_trocr": _wer(ref, pred_t),
            }
        )

    ru = [x for x in lines if x["lang"] == "ru"]
    en = [x for x in lines if x["lang"] == "en"]

    def subset_cer(subset, cer_key):
        if not subset:
            return None
        return sum(x[cer_key] for x in subset) / len(subset)

    summary = {
        "manifest": str(MANIFEST),
        "n": len(lines),
        "cer_trocr_mean": sum(x["cer_trocr"] for x in lines) / (len(lines) or 1),
        "cer_easyocr_mean": sum(x["cer_easyocr"] for x in lines) / (len(lines) or 1),
        "wer_trocr_mean": sum(x["wer_trocr"] for x in lines) / (len(lines) or 1),
        "exact_trocr": sum(1 for x in lines if x["trocr"] == x["ref"]),
        "cer_trocr_ru_n6": subset_cer(ru, "cer_trocr"),
        "cer_trocr_en_n2": subset_cer(en, "cer_trocr"),
        "lines": lines,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "lines"}, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()