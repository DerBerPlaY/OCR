"""Exact Match на UniMER-Test через локальный UniMERNet.

Пример (после скачивания весов в models/hf_pretrained/unimernet_tiny):

    python scripts/eval_unimer_em.py --subset spe --limit 20
    python scripts/eval_unimer_em.py --check-pairs
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

try:
    from app.modules.latex_formula import polish_formula_latex
except ImportError:
    polish_formula_latex = None
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUBSETS = ("spe", "cpe", "sce", "hwe")
DEFAULT_ROOT = ROOT / "data" / "datasets" / "unimer" / "extracted" / "UniMER-Test" / "UniMER-Test"
DEFAULT_MODEL = ROOT / "models" / "hf_pretrained" / "unimernet_tiny"

_TEXT_REG = r"(\\(operatorname|mathrm|text|mathbf)\s?\*? {.*?})"
_LETTER = "[a-zA-Z]"
_NOLETTER = r"[\W_^\d]"


def normalize_text(text: str) -> str:
    """Как в официальном test.py UniMERNet: убрать лишние пробелы в LaTeX."""
    names = [item[0].replace(" ", "") for item in re.findall(_TEXT_REG, text)]
    text = re.sub(_TEXT_REG, lambda _match: str(names.pop(0)), text)
    news = text
    while True:
        text = news
        news = re.sub(
            rf"(?!\\ )({_NOLETTER})\s+?({_NOLETTER})",
            r"\1\2",
            text,
        )
        news = re.sub(
            rf"(?!\\ )({_NOLETTER})\s+?({_LETTER})",
            r"\1\2",
            news,
        )
        news = re.sub(rf"({_LETTER})\s+?({_NOLETTER})", r"\1\2", news)
        if news == text:
            break
    return text


def load_pairs(root: Path, subset: str) -> list[tuple[Path, str]]:
    image_dir = root / subset
    math_file = root / f"{subset}.txt"
    names = {p.name for p in image_dir.iterdir() if p.suffix.lower() == ".png"}
    pairs: list[tuple[Path, str]] = []
    with math_file.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            image_name = f"{index:07d}.png"
            if line.strip() and image_name in names:
                pairs.append((image_dir / image_name, line.strip()))
    n_png = len(names)
    if len(pairs) != n_png:
        print(
            f"warning {subset}: пар {len(pairs)}, png {n_png}",
            flush=True,
        )
    return pairs


def exact_match(predictions: list[str], references: list[str]) -> dict:
    assert len(predictions) == len(references)
    hits = 0
    edit_sum = 0.0
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        Levenshtein = None
    for pred, ref in zip(predictions, references):
        if pred == ref:
            hits += 1
        if Levenshtein is not None and ref:
            edit_sum += Levenshtein.normalized_distance(pred, ref)
    n = len(references) or 1
    return {
        "n": len(references),
        "exact_match": hits / n,
        "exact_hits": hits,
        "norm_edit": (edit_sum / n) if Levenshtein is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--subset", default="spe", help="spe|cpe|sce|hwe|all")
    parser.add_argument("--limit", type=int, default=0, help="0 = весь subset")
    parser.add_argument("--device", default=None, help="cuda|cpu, по умолчанию cuda если есть")
    parser.add_argument("--check-pairs", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="KV-cache. Сверяйте с прогоном без флага: на 4.57 cache раньше ломал декодер",
    )
    parser.add_argument(
        "--polish",
        action="store_true",
        help="polish_formula_latex (как в A5); для отчётного EM обычно не нужен",
    )
    args = parser.parse_args()

    subsets = list(SUBSETS) if args.subset == "all" else [args.subset]
    unknown = [name for name in subsets if name not in SUBSETS]
    if unknown:
        raise SystemExit(f"Неизвестный subset: {unknown}")

    summary = {}
    for subset in subsets:
        pairs = load_pairs(args.root, subset)
        print(f"{subset}: {len(pairs)} пар", flush=True)
        summary[subset] = {"pairs": len(pairs)}

    if args.check_pairs:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    from app.modules.unimernet_infer import UniMERNetRecognizer

    recognizer = UniMERNetRecognizer(args.model_dir, device=args.device)
    report = {}
    for subset in subsets:
        pairs = load_pairs(args.root, subset)
        if args.limit > 0:
            pairs = pairs[: args.limit]
        preds = []
        refs = []
        samples = []
        batch_size = max(1, args.batch)
        total = len(pairs)
        for start in range(0, total, batch_size):
            chunk = pairs[start : start + batch_size]
            images = [Image.open(path).convert("RGB") for path, _latex in chunk]
            predicted = recognizer.predict_pils(images, use_cache=args.use_cache)
            for offset, ((path, latex), pred) in enumerate(zip(chunk, predicted), start=1):
                index = start + offset
                if args.polish and polish_formula_latex is not None:
                    pred = polish_formula_latex(pred)
                preds.append(normalize_text(pred))
                refs.append(normalize_text(latex))
                if index <= 3 or index == total:
                    samples.append({"file": path.name, "pred": preds[-1], "ref": refs[-1]})
            done = min(start + batch_size, total)
            if done % 20 < batch_size or done == total:
                print(f"  {subset} {done}/{total}", flush=True)
        metrics = exact_match(preds, refs)
        metrics["samples"] = samples
        report[subset] = metrics
        em = metrics["exact_match"]
        print(f"{subset} EM={em:.4f} n={metrics['n']}", flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
