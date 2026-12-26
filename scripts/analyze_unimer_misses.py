"""Разбор промахов Exact Match на UniMER-Test: edit distance и «косметика».

Пример:
    python scripts/analyze_unimer_misses.py --per-subset 300 --use-cache
    python scripts/analyze_unimer_misses.py --subset spe --per-subset 500 --out data/eval/unimer_miss_analysis.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_EVAL = ROOT / "scripts" / "eval_unimer_em.py"
_spec = importlib.util.spec_from_file_location("eval_unimer_em", _EVAL)
_eval = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_eval)

normalize_text = _eval.normalize_text
load_pairs = _eval.load_pairs
SUBSETS = _eval.SUBSETS
DEFAULT_ROOT = _eval.DEFAULT_ROOT
DEFAULT_MODEL = _eval.DEFAULT_MODEL

_SPACE_CMD = re.compile(r"\\(?:quad|qquad|;|,|\!|\:|\>|\<|\ )+")
_BIG_CMD = re.compile(
    r"\\(?:big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|left|right)\b"
)
_BOLD_CMD = re.compile(r"\\(?:boldsymbol|bm)\b")
_TRAIL_PUNCT = re.compile(r"[.,;\s]+$")


def _strip_spacing_cmds(text: str) -> str:
    return _SPACE_CMD.sub("", text)


def _strip_big_delim_cmds(text: str) -> str:
    out = _BIG_CMD.sub("", text)
    out = re.sub(r"\\(?:big|Big|bigg|Bigg)([(){}[\]|])", r"\1", out)
    return out


def _mathbf_only(text: str) -> str:
    return _BOLD_CMD.sub(r"\\mathbf", text)


def _trail_chop(text: str) -> str:
    return _TRAIL_PUNCT.sub("", text)


def classify_cosmetic(pred: str, ref: str) -> list[str]:
    if pred == ref:
        return []
    tags: list[str] = []
    if _strip_spacing_cmds(pred) == _strip_spacing_cmds(ref):
        tags.append("spacing_cmds")
    if _trail_chop(pred) == _trail_chop(ref):
        tags.append("trail_punct")
    if _mathbf_only(pred) == _mathbf_only(ref):
        tags.append("bm_vs_mathbf")
    pd = _strip_big_delim_cmds(pred)
    rd = _strip_big_delim_cmds(ref)
    if pd == rd:
        tags.append("delim_size_cmds")
    comb = _strip_spacing_cmds(_strip_big_delim_cmds(_mathbf_only(_trail_chop(pred))))
    comb_ref = _strip_spacing_cmds(_strip_big_delim_cmds(_mathbf_only(_trail_chop(ref))))
    if comb == comb_ref and comb != pred:
        tags.append("combined_light")
    return tags


def edit_bucket(dist: float) -> str:
    if dist <= 0.0:
        return "exact"
    if dist < 0.02:
        return "edit_lt_0.02"
    if dist < 0.05:
        return "edit_lt_0.05"
    if dist < 0.10:
        return "edit_lt_0.10"
    if dist < 0.25:
        return "edit_lt_0.25"
    return "edit_ge_0.25"


def sample_pairs(
    pairs: list[tuple[Path, str]], limit: int, seed: int
) -> list[tuple[Path, str]]:
    if limit <= 0 or limit >= len(pairs):
        return pairs
    rng = random.Random(seed)
    indices = rng.sample(range(len(pairs)), limit)
    indices.sort()
    return [pairs[i] for i in indices]


def analyze_subset(
    recognizer,
    pairs: list[tuple[Path, str]],
    batch: int,
    use_cache: bool,
    examples_per_bucket: int,
) -> dict[str, Any]:
    from rapidfuzz.distance import Levenshtein

    preds_raw: list[str] = []
    batch_size = max(1, batch)
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        images = [Image.open(path).convert("RGB") for path, _ in chunk]
        preds_raw.extend(recognizer.predict_pils(images, use_cache=use_cache))

    records: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    cosmetic_tag_counts: Counter[str] = Counter()
    miss_cosmetic_any = 0
    miss_edit_lt_005 = 0
    misses = 0

    for (path, ref_raw), pred_raw in zip(pairs, preds_raw):
        ref = normalize_text(ref_raw)
        pred = normalize_text(pred_raw)
        dist = Levenshtein.normalized_distance(pred, ref) if ref else 1.0
        hit = pred == ref
        bucket = edit_bucket(dist if not hit else 0.0)
        bucket_counts[bucket] += 1
        tags: list[str] = []
        if not hit:
            misses += 1
            tags = classify_cosmetic(pred, ref)
            if tags:
                miss_cosmetic_any += 1
                for tag in tags:
                    cosmetic_tag_counts[tag] += 1
            if dist < 0.05:
                miss_edit_lt_005 += 1
        records.append(
            {
                "file": path.name,
                "hit": hit,
                "norm_edit": dist,
                "bucket": bucket,
                "cosmetic_tags": tags,
                "pred": pred,
                "ref": ref,
            }
        )

    n = len(records)
    hits = sum(1 for r in records if r["hit"])
    examples: dict[str, list[dict]] = {}
    for bucket in (
        "edit_lt_0.02",
        "edit_lt_0.05",
        "edit_lt_0.10",
        "edit_lt_0.25",
        "edit_ge_0.25",
    ):
        pool = [r for r in records if r["bucket"] == bucket][:examples_per_bucket]
        examples[bucket] = [
            {
                "file": r["file"],
                "norm_edit": round(r["norm_edit"], 4),
                "cosmetic_tags": r["cosmetic_tags"],
                "pred": r["pred"][:280],
                "ref": r["ref"][:280],
            }
            for r in pool
        ]

    relaxed_extra = sum(
        1
        for r in records
        if not r["hit"] and (r["cosmetic_tags"] or r["norm_edit"] < 0.05)
    )
    relaxed_hits = hits + relaxed_extra
    em = hits / n if n else 0.0
    mean_edit = sum(r["norm_edit"] for r in records) / n if n else 0.0

    return {
        "n": n,
        "exact_match": em,
        "exact_hits": hits,
        "mean_norm_edit": mean_edit,
        "misses": misses,
        "miss_edit_lt_0.05": miss_edit_lt_005,
        "miss_with_cosmetic_tag": miss_cosmetic_any,
        "relaxed_near_match": relaxed_hits,
        "relaxed_em": relaxed_hits / n if n else 0.0,
        "edit_buckets": dict(bucket_counts),
        "cosmetic_tags_on_misses": dict(cosmetic_tag_counts),
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--subset", default="all", help="spe|cpe|sce|hwe|all")
    parser.add_argument("--per-subset", type=int, default=300, help="0 = весь subset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "eval" / "unimer_miss_analysis.json")
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()

    subsets = list(SUBSETS) if args.subset == "all" else [args.subset]
    if args.subset != "all" and args.subset not in SUBSETS:
        raise SystemExit(f"Неизвестный subset: {args.subset}")

    from app.modules.unimernet_infer import UniMERNetRecognizer

    recognizer = UniMERNetRecognizer(args.model_dir, device=args.device)
    report: dict[str, Any] = {
        "model_dir": str(args.model_dir),
        "per_subset": args.per_subset,
        "seed": args.seed,
        "subsets": {},
    }

    for subset in subsets:
        pairs = load_pairs(args.root, subset)
        sub_seed = args.seed + sum(ord(ch) for ch in subset)
        pairs = sample_pairs(pairs, args.per_subset, sub_seed)
        print(f"{subset}: анализ n={len(pairs)}", flush=True)
        report["subsets"][subset] = analyze_subset(
            recognizer,
            pairs,
            args.batch,
            args.use_cache,
            args.examples,
        )
        s = report["subsets"][subset]
        print(
            f"  EM={s['exact_match']:.4f} relaxed={s['relaxed_em']:.4f} "
            f"misses={s['misses']} cosmetic_tag={s['miss_with_cosmetic_tag']} "
            f"edit<0.05_miss={s['miss_edit_lt_0.05']}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {args.out}", flush=True)


if __name__ == "__main__":
    main()