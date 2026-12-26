"""TEDS структуры таблиц PubTables-1M.

Архивы лежат вперемешку в data/datasets/pubtables-1m/extracted/:
XML разметки и JPG кропов в одном каталоге, а test_filelist.txt ссылается
на несуществующий префикс test/. В XML структуры нет текста ячеек, поэтому
считается структурный TEDS (пустые ячейки, colspan/rowspan из spanning cell).

    python scripts/eval_teds.py --check 5
    python scripts/eval_teds.py --predict --limit 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = ROOT / "data" / "datasets" / "pubtables-1m" / "extracted"

_COL_NAMES = {"table column"}
_SPAN_NAMES = {"table spanning cell"}


class Node:
    def __init__(
        self,
        tag: str,
        children: Optional[list] = None,
        text: str = "",
        colspan: int = 1,
        rowspan: int = 1,
    ) -> None:
        self.tag = tag
        self.children = children or []
        self.text = text
        self.colspan = colspan
        self.rowspan = rowspan


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    prev = list(range(len(right) + 1))
    for i, ca in enumerate(left, 1):
        cur = [i]
        for j, cb in enumerate(right, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _rename_cost(left: Node, right: Node) -> float:
    if left.tag != right.tag:
        return 1.0
    if left.tag != "td":
        return 0.0
    if left.colspan != right.colspan or left.rowspan != right.rowspan:
        return 1.0
    if not left.text and not right.text:
        return 0.0
    return _levenshtein(left.text, right.text) / float(max(len(left.text), len(right.text), 1))


def _node_count(node: Node) -> int:
    return 1 + sum(_node_count(child) for child in node.children)


def _delete_cost(node: Node, memo: dict) -> float:
    cached = memo.get(id(node))
    if cached is not None:
        return cached
    cost = 1.0 + sum(_delete_cost(child, memo) for child in node.children)
    memo[id(node)] = cost
    return cost


def _forest_cost(left: list, right: list, memo: dict, delete_memo: dict) -> float:
    key = (tuple(id(node) for node in left), tuple(id(node) for node in right))
    cached = memo.get(key)
    if cached is not None:
        return cached
    n_left = len(left)
    n_right = len(right)
    dp = [[0.0] * (n_right + 1) for _ in range(n_left + 1)]
    for i in range(1, n_left + 1):
        dp[i][0] = dp[i - 1][0] + _delete_cost(left[i - 1], delete_memo)
    for j in range(1, n_right + 1):
        dp[0][j] = dp[0][j - 1] + _delete_cost(right[j - 1], delete_memo)
    for i in range(1, n_left + 1):
        for j in range(1, n_right + 1):
            dp[i][j] = min(
                dp[i - 1][j] + _delete_cost(left[i - 1], delete_memo),
                dp[i][j - 1] + _delete_cost(right[j - 1], delete_memo),
                dp[i - 1][j - 1] + _tree_cost(left[i - 1], right[j - 1], memo, delete_memo),
            )
    memo[key] = dp[-1][-1]
    return dp[-1][-1]


def _tree_cost(left: Node, right: Node, memo: dict, delete_memo: dict) -> float:
    key = (id(left), id(right))
    cached = memo.get(key)
    if cached is not None:
        return cached
    cost = _rename_cost(left, right) + _forest_cost(
        left.children, right.children, memo, delete_memo
    )
    memo[key] = cost
    return cost


def teds(left: Node, right: Node) -> float:
    delete_memo: dict = {}
    dist = _tree_cost(left, right, {}, delete_memo)
    denom = max(_node_count(left), _node_count(right), 1)
    score = 1.0 - dist / float(denom)
    if score < 0.0:
        return 0.0
    return score


def _overlap_ratio(left: tuple, right: tuple, axis: int) -> float:
    if axis == 1:
        a1, a2 = left[1], left[3]
        b1, b2 = right[1], right[3]
    else:
        a1, a2 = left[0], left[2]
        b1, b2 = right[0], right[2]
    overlap = max(0.0, min(a2, b2) - max(a1, b1))
    short = max(1e-6, min(a2 - a1, b2 - b1))
    return overlap / short


def _dedupe(boxes: list, axis: int) -> list:
    ordered = sorted(boxes, key=lambda box: box[axis])
    kept: list = []
    for box in ordered:
        if any(_overlap_ratio(box, previous, axis) > 0.5 for previous in kept):
            continue
        kept.append(box)
    return kept


def parse_voc(path: Path) -> list:
    root = ET.parse(path).getroot()
    objects = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        box = obj.find("bndbox")
        if box is None:
            continue
        objects.append(
            {
                "name": name,
                "box": (
                    float(box.findtext("xmin") or 0),
                    float(box.findtext("ymin") or 0),
                    float(box.findtext("xmax") or 0),
                    float(box.findtext("ymax") or 0),
                ),
                "text": (obj.findtext("text") or obj.findtext("content") or "").strip(),
            }
        )
    return objects


def _row_boxes(objects: list) -> list:
    """`table column header` в PubTables — объединение нескольких `table row`.

    Если под ним уже есть строки, контейнер не добавляется: иначе дедуп
    по перекрытию стирает уровни шапки. У TATR шапка часто приходит только
    как column header, без отдельных row — тогда бокс остаётся строкой.
    """
    rows = [item["box"] for item in objects if item["name"] == "table row"]
    extras = [
        item["box"]
        for item in objects
        if item["name"] in {"table column header", "table projected row header"}
    ]
    if not rows:
        return _dedupe(extras, 1)
    kept = list(rows)
    for extra in extras:
        if any(_overlap_ratio(extra, row, 1) > 0.5 for row in kept):
            continue
        kept.append(extra)
    return _dedupe(kept, 1)


def objects_to_tree(objects: list) -> Node:
    rows = _row_boxes(objects)
    cols = _dedupe([item["box"] for item in objects if item["name"] in _COL_NAMES], 0)
    rows.sort(key=lambda box: box[1])
    cols.sort(key=lambda box: box[0])
    origin = {}
    covered = set()
    for item in objects:
        if item["name"] not in _SPAN_NAMES:
            continue
        row_ids = [
            index
            for index, row in enumerate(rows)
            if _overlap_ratio(item["box"], row, 1) >= 0.5
        ]
        col_ids = [
            index
            for index, col in enumerate(cols)
            if _overlap_ratio(item["box"], col, 0) >= 0.5
        ]
        if not row_ids or not col_ids:
            continue
        r0, r1 = min(row_ids), max(row_ids)
        c0, c1 = min(col_ids), max(col_ids)
        origin[(r0, c0)] = (r1 - r0 + 1, c1 - c0 + 1, item["text"])
        for row_index in range(r0, r1 + 1):
            for col_index in range(c0, c1 + 1):
                if (row_index, col_index) != (r0, c0):
                    covered.add((row_index, col_index))
    row_nodes = []
    for row_index in range(len(rows)):
        cells = []
        for col_index in range(len(cols)):
            if (row_index, col_index) in covered:
                continue
            if (row_index, col_index) in origin:
                rowspan, colspan, text = origin[(row_index, col_index)]
            else:
                rowspan, colspan, text = 1, 1, ""
            cells.append(Node("td", text=text, colspan=colspan, rowspan=rowspan))
        row_nodes.append(Node("tr", cells))
    return Node("table", row_nodes)


def tree_to_html(node: Node) -> str:
    if node.tag == "td":
        attrs = ""
        if node.colspan > 1:
            attrs += f' colspan="{node.colspan}"'
        if node.rowspan > 1:
            attrs += f' rowspan="{node.rowspan}"'
        text = (
            node.text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        return f"<td{attrs}>{text}</td>"
    inner = "".join(tree_to_html(child) for child in node.children)
    return f"<{node.tag}>{inner}</{node.tag}>"


def count_pairs(root: Path) -> int:
    total = 0
    with os.scandir(root) as iterator:
        for entry in iterator:
            name = entry.name
            if not name.endswith(".xml") or "_table_" not in name:
                continue
            if (root / (name[:-4] + ".jpg")).is_file():
                total += 1
    return total


def sample_pairs(root: Path, limit: int, spread: bool = False) -> list:
    found = []
    with os.scandir(root) as iterator:
        names = sorted(
            entry.name
            for entry in iterator
            if entry.name.endswith(".xml") and "_table_" in entry.name
        )
    for name in names:
        jpg = root / (name[:-4] + ".jpg")
        if jpg.is_file():
            found.append((root / name, jpg))
    if limit and len(found) > limit:
        if spread:
            step = len(found) / float(limit)
            found = [found[int(index * step)] for index in range(limit)]
        else:
            found = found[:limit]
    return found


def filelist_resolve_rate(root: Path, sample: int = 200) -> dict:
    listed = root / "test_filelist.txt"
    if not listed.is_file():
        return {"filelist": False}
    nested = 0
    flat = 0
    missing = 0
    seen = 0
    with listed.open(encoding="utf-8") as handle:
        for line in handle:
            rel = line.strip()
            if not rel:
                continue
            seen += 1
            if (root / rel).is_file():
                nested += 1
            elif (root / Path(rel).name).is_file():
                flat += 1
            else:
                missing += 1
            if seen >= sample:
                break
    return {
        "filelist": True,
        "sampled": seen,
        "nested": nested,
        "flat_basename": flat,
        "missing": missing,
    }


def predict_tree(image_path: Path, settings) -> Node:
    import numpy as np
    from PIL import Image

    from app.modules.object_detect import detect_objects

    image = Image.open(image_path).convert("RGB")
    bgr = np.ascontiguousarray(np.array(image)[:, :, ::-1])
    device = settings.device
    try:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
    except Exception:
        device = "cpu"
    raw = detect_objects(
        bgr,
        settings.table_structure_model,
        device,
        settings.table_score_threshold,
    )
    objects = []
    for name, _score, bbox in raw:
        objects.append(
            {
                "name": name.lower(),
                "box": (bbox.x, bbox.y, bbox.x + bbox.w, bbox.y + bbox.h),
                "text": "",
            }
        )
    return objects_to_tree(objects)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--check", type=int, default=0, help="Сколько GT-пар проверить без модели")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.check <= 0 and not args.predict:
        args.check = 5

    report = {
        "pairs_with_jpg": count_pairs(args.root),
        "filelist": filelist_resolve_rate(args.root),
    }
    print(json.dumps({"index": report}, ensure_ascii=False), flush=True)

    if args.check > 0:
        checks = []
        for xml_path, _jpg in sample_pairs(args.root, args.check):
            tree = objects_to_tree(parse_voc(xml_path))
            identical = teds(tree, tree)
            dropped = Node("table", tree.children[:-1] if tree.children else [])
            checks.append(
                {
                    "file": xml_path.name,
                    "rows": len(tree.children),
                    "teds_identity": round(identical, 4),
                    "teds_drop_last_row": round(teds(tree, dropped), 4),
                    "html": tree_to_html(tree)[:240],
                }
            )
            print(
                f"check {xml_path.name} rows={len(tree.children)} "
                f"id={identical:.3f} drop={checks[-1]['teds_drop_last_row']:.3f}",
                flush=True,
            )
        report["check"] = checks

    if args.predict:
        from app.config import apply_local_model_defaults, get_settings

        settings = apply_local_model_defaults(get_settings())
        predicted = []
        for xml_path, jpg in sample_pairs(args.root, args.limit, spread=True):
            truth = objects_to_tree(parse_voc(xml_path))
            guess = predict_tree(jpg, settings)
            score = teds(truth, guess)
            row = {
                "file": xml_path.name,
                "teds": round(score, 4),
                "gt_rows": len(truth.children),
                "pred_rows": len(guess.children),
            }
            predicted.append(row)
            print(
                f"predict {xml_path.name} TEDS={score:.4f} "
                f"gt_rows={row['gt_rows']} pred_rows={row['pred_rows']}",
                flush=True,
            )
        report["predict"] = predicted
        if predicted:
            report["teds_mean"] = sum(item["teds"] for item in predicted) / len(predicted)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
