"""CER/WER по data/eval/doc_pages/manifest.jsonl (поле ref — эталон)."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from finetune_trocr_ru import _levenshtein  # noqa: E402

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def _wer(ref: str, pred: str) -> float:
    ref_words = ref.split()
    pred_words = pred.split()
    if not ref_words:
        return 0.0 if not pred_words else 1.0
    m = len(ref_words)
    # word-level Levenshtein
    dp = list(range(len(pred_words) + 1))
    for i, rw in enumerate(ref_words, 1):
        prev = dp[0]
        dp[0] = i
        for j, pw in enumerate(pred_words, 1):
            cur = dp[j]
            cost = 0 if rw == pw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / m


def _cer_line(ref: str, pred: str) -> float:
    ref = ref.strip()
    pred = pred.strip()
    if not ref:
        return 0.0 if not pred else 1.0
    return _levenshtein(pred, ref) / len(ref)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "eval" / "doc_pages" / "manifest.jsonl",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "eval" / "doc_pages_cer.json")
    args = parser.parse_args()
    base = args.manifest.parent

    models: dict[str, tuple] = {}

    def predict(crop_bgr: np.ndarray, lang: str) -> str:
        model_dir = (
            ROOT / "models" / "ru-trocr"
            if lang == "ru"
            else ROOT / "models" / "hf_pretrained" / "trocr-base-printed"
        )
        if lang not in models:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            proc = TrOCRProcessor.from_pretrained(model_dir)
            model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
            model.eval()
            models[lang] = (proc, model, device)
        proc, model, device = models[lang]
        rgb = crop_bgr[:, :, ::-1]
        pil = Image.fromarray(rgb)
        pixels = proc(pil, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            ids = model.generate(pixels, max_new_tokens=256)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    rows_in = []
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows_in.append(json.loads(line))

    evaluated = []
    cer_sum = 0.0
    wer_sum = 0.0
    exact = 0
    skipped = 0
    for row in rows_in:
        ref = (row.get("ref") or "").strip()
        if not ref:
            skipped += 1
            continue
        lang = row.get("lang", "en")
        crop_path = base / row["file"]
        if not crop_path.is_file():
            crop_path = ROOT / "data" / "eval" / "doc_pages" / row["file"]
        crop_bgr = cv2.imread(str(crop_path))
        if crop_bgr is None:
            skipped += 1
            continue
        pred = predict(crop_bgr, lang)

        cer = _cer_line(ref, pred)
        wer = _wer(ref, pred)
        cer_sum += cer
        wer_sum += wer
        if pred.strip() == ref:
            exact += 1
        evaluated.append(
            {
                "id": row.get("id"),
                "ref": ref,
                "pred": pred,
                "cer": cer,
                "wer": wer,
                "lang": lang,
            }
        )

    n = len(evaluated) or 1
    summary = {
        "manifest": str(args.manifest),
        "n_evaluated": len(evaluated),
        "n_skipped_empty_ref": skipped,
        "cer_mean": cer_sum / n if evaluated else None,
        "wer_mean": wer_sum / n if evaluated else None,
        "exact": exact,
        "lines": evaluated,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "lines"}, ensure_ascii=False, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()