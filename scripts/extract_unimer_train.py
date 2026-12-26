"""Распаковка UniMER-1M.zip (~1M файлов). Запускать отдельно перед train A5."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "download_datasets", ROOT / "scripts" / "download_datasets.py"
)
if spec is None or spec.loader is None:
    raise RuntimeError("download_datasets.py not found")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def main() -> int:
    zpath = dl.DATA_ROOT / "unimer" / "archives" / "UniMER-1M.zip"
    out = dl.DATA_ROOT / "unimer" / "extracted" / "UniMER-1M"
    if not zpath.is_file():
        print(f"Нет архива: {zpath}", file=sys.stderr)
        return 1
    if dl._unimer_extract_done(out, "UniMER-1M.zip"):
        print(f"Уже распаковано: {out}")
        return 0
    print("Ожидайте 1–3+ часа; прогресс в логе каждые 10000 файлов.")
    dl.extract_zip(zpath, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())