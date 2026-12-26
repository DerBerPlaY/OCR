"""CLI: постобработка строки LaTeX; проверка на примерах из unimer_miss_analysis.json."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.modules.latex_formula import polish_formula_latex

_EVAL = ROOT / "scripts" / "eval_unimer_em.py"
_spec = importlib.util.spec_from_file_location("eval_unimer_em", _EVAL)
_eval = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_eval)
normalize_text = _eval.normalize_text


def bench_on_analysis(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    total = hits_before = hits_after = 0
    improved = 0
    for subset, block in data.get("subsets", {}).items():
        for bucket in block.get("examples", {}).values():
            for item in bucket:
                pred = item.get("pred", "")
                ref = item.get("ref", "")
                if not ref:
                    continue
                total += 1
                p0 = normalize_text(pred)
                r = normalize_text(ref)
                if p0 == r:
                    hits_before += 1
                polished = normalize_text(polish_formula_latex(pred))
                if polished == r:
                    hits_after += 1
                elif p0 != r and polished == r:
                    improved += 1
    return {
        "n": total,
        "em_before": hits_before / total if total else 0.0,
        "em_after_polish": hits_after / total if total else 0.0,
        "newly_matched": improved,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", default="", help="Строка LaTeX (или stdin)")
    parser.add_argument(
        "--analysis",
        type=Path,
        default=ROOT / "data" / "eval" / "unimer_miss_analysis.json",
        help="Оценить EM на сохранённых примерах промахов",
    )
    parser.add_argument("--bench", action="store_true", help="Только --analysis")
    args = parser.parse_args()

    if args.bench or not args.text:
        if args.analysis.is_file():
            result = bench_on_analysis(args.analysis)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"нет файла {args.analysis}", file=sys.stderr)
            raise SystemExit(1)
        if args.bench:
            return

    raw = args.text or sys.stdin.read().strip()
    print(polish_formula_latex(raw))


if __name__ == "__main__":
    main()