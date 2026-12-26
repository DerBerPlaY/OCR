"""
Скачивание датасетов для translator_ocr (A2–A5).

Источники:
  - UniMER:     wanderkid/UniMER_Dataset (HF)
  - PubTables:  bsmock/pubtables-1m (HF, tar.gz)
  - PubLayNet:  jordanparker6/publaynet (HF, streaming → локальный экспорт)

Профили (по «сложности» блоков, не 100 GB на таблицы):
  balanced (рекомендуется) ~12–20 GB: UniMER train+test, PubLayNet ~2k стр., PubTables
            только XML + Structure test (кропы таблиц), TrOCR EN — без Detection_Images 7 GB
  quick   — минимальный sanity (~1–3 GB): eval без тяжёлых train
  train   — дообучение: + PubTables train tar, больше PubLayNet
  full    — всё с HF (100+ GB), только если реально учите TATR с нуля на всём PubTables

Примеры (PowerShell):
  cd D:\\Prog\\NIR\\translator_ocr
  pip install huggingface_hub datasets tqdm
  python scripts/download_datasets.py --profile quick --datasets unimer,pubtables,publaynet
  python scripts/download_datasets.py --profile train --datasets pubtables --extract
  python scripts/download_datasets.py --profile full --datasets all
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "datasets"
MANIFEST = DATA_ROOT / "manifest.json"

# --- PubTables (bsmock/pubtables-1m) -----------------------------------------

PUBTABLES_REPO = "bsmock/pubtables-1m"

# Только списки файлов и XML (лёгкие, ~сотни MB суммарно)
PUBTABLES_META = [
    "PubTables-1M-Detection_Filelists.tar.gz",
    "PubTables-1M-Detection_Annotations_Val.tar.gz",
    "PubTables-1M-Detection_Annotations_Test.tar.gz",
    "PubTables-1M-Structure_Filelists.tar.gz",
    "PubTables-1M-Structure_Annotations_Val.tar.gz",
    "PubTables-1M-Structure_Annotations_Test.tar.gz",
]

# Полные JPEG страниц (детекция таблицы на странице) — очень тяжёлые
PUBTABLES_DETECTION_IMAGES = {
    "test": "PubTables-1M-Detection_Images_Test.tar.gz",   # ~7 GB
    "val": "PubTables-1M-Detection_Images_Val.tar.gz",     # ~7.5 GB
}

# Вырезанные таблицы (structure recognition, TATR) — меньше, но val/test всё равно GB+
PUBTABLES_STRUCTURE_IMAGES = {
    "test": "PubTables-1M-Structure_Images_Test.tar.gz",
    "val": "PubTables-1M-Structure_Images_Val.tar.gz",
}

PUBTABLES_TRAIN_EXTRA = [
    "PubTables-1M-Detection_Annotations_Train.tar.gz",
    "PubTables-1M-Detection_Images_Train_Part1.tar.gz",
    "PubTables-1M-Structure_Annotations_Train.tar.gz",
    "PubTables-1M-Structure_Images_Train.tar.gz",
    "PubTables-1M-Structure_Table_Words.tar.gz",
    "PubTables-1M-Detection_Page_Words.tar.gz",
]

PUBTABLES_TRAIN_PART2 = [
    "PubTables-1M-Detection_Images_Train_Part2.tar.gz",
]

PUBTABLES_FULL_EXTRA = [
    "PubTables-1M-PDF_Annotations.tar.gz",
]

UNIMER_REPO = "wanderkid/UniMER_Dataset"
PUBLAYNET_REPO = "jordanparker6/publaynet"

# Сложность в курсаче (субъективно) → целевой порядок объёма данных на диске
# A3 RU: синтетика генерируется локально (не этот скрипт) ~2–5 GB
PROFILE_POLICY = {
    "balanced": {
        "rationale": "Равномерно: формулы и layout тяжёлее таблиц (таблицы — готовый TATR + малый eval)",
        "pubtables_images": "structure-test",
        "publaynet_samples": 2000,
        "unimer_1m": True,
        "unimer_extract": "test",
        "auto_trocr": True,
        "est_gb": "12–20",
    },
    "quick": {
        "rationale": "Проверка пайплайна, почти без train",
        "pubtables_images": "none",
        "publaynet_samples": 400,
        "unimer_1m": False,
        "unimer_extract": "test",
        "auto_trocr": False,
        "est_gb": "1–3",
    },
    "train": {
        "rationale": "Дообучение: полный UniMER-1M, PubTables train, больше layout",
        "pubtables_images": "none",
        "publaynet_samples": 5000,
        "unimer_1m": True,
        "unimer_extract": "all",
        "auto_trocr": True,
        "est_gb": "30–50",
    },
    "full": {
        "rationale": "Исследовательский полный корпус",
        "pubtables_images": "all",
        "publaynet_samples": 0,
        "unimer_1m": True,
        "unimer_extract": "all",
        "auto_trocr": True,
        "est_gb": "100+",
    },
}


def _log(msg: str) -> None:
    print(msg, flush=True)


def _ensure_hf() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Установите: pip install huggingface_hub datasets tqdm"
        ) from exc


def hf_fetch(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    *,
    repo_type: str = "dataset",
) -> Path:
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type=repo_type,
        local_dir=str(dest_dir),
    )
    return Path(path)


def _unimer_extract_done(out: Path, archive_name: str) -> bool:
    """Без rglob по миллиону файлов."""
    marker = out / ".extract_complete"
    if marker.is_file():
        return True
    if archive_name == "UniMER-Test.zip":
        spe = out / "UniMER-Test" / "spe" / "0000000.png"
        if not spe.is_file():
            spe = out / "spe" / "0000000.png"
        return spe.is_file()
    if archive_name == "UniMER-1M.zip":
        train_txt = out / "UniMER-1M" / "train.txt"
        if not train_txt.is_file():
            train_txt = out / "train.txt"
        return train_txt.is_file()
    return False


def extract_zip(path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "r") as zf:
        members = zf.namelist()
        total = len(members)
        _log(f"  распаковка {path.name}: {total} файлов в {dest} ...")
        for i, member in enumerate(members, start=1):
            zf.extract(member, dest)
            if i % 10000 == 0 or i == total:
                _log(f"    {path.name}: {i}/{total} ({100 * i // max(total, 1)}%)")
    (dest / ".extract_complete").write_text(
        f"{path.name}\n", encoding="utf-8"
    )
    _log(f"  готово: {path.name}")


def extract_targz(path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:gz") as tf:
        tf.extractall(dest)
    _log(f"  распаковано: {path.name} -> {dest}")


def pubtables_files_for_profile(
    profile: str,
    *,
    pubtables_images: str,
) -> List[str]:
    images_mode = pubtables_images.lower()
    extra_images: List[str] = []
    if images_mode == "none":
        pass
    elif images_mode == "test":
        extra_images = [
            PUBTABLES_DETECTION_IMAGES["test"],
            PUBTABLES_STRUCTURE_IMAGES["test"],
        ]
    elif images_mode == "val":
        extra_images = [
            PUBTABLES_DETECTION_IMAGES["val"],
            PUBTABLES_STRUCTURE_IMAGES["val"],
        ]
    elif images_mode == "eval":
        extra_images = list(PUBTABLES_DETECTION_IMAGES.values()) + list(
            PUBTABLES_STRUCTURE_IMAGES.values()
        )
    elif images_mode == "all":
        extra_images = list(PUBTABLES_DETECTION_IMAGES.values()) + list(
            PUBTABLES_STRUCTURE_IMAGES.values()
        )
    elif images_mode == "structure-test":
        # ~1–3 GB: только вырезанные таблицы test — для TEDS / fine-tune A4 без 7 GB страниц
        extra_images = [PUBTABLES_STRUCTURE_IMAGES["test"]]
    else:
        raise ValueError(f"Неизвестный --pubtables-images: {pubtables_images}")

    if profile in ("quick", "balanced"):
        return PUBTABLES_META + extra_images
    if profile == "train":
        files = PUBTABLES_META + PUBTABLES_TRAIN_EXTRA
        if images_mode != "none":
            files = files + [f for f in extra_images if f not in files]
        return files
    if profile == "full":
        return (
            PUBTABLES_META
            + list(PUBTABLES_DETECTION_IMAGES.values())
            + list(PUBTABLES_STRUCTURE_IMAGES.values())
            + PUBTABLES_TRAIN_EXTRA
            + PUBTABLES_TRAIN_PART2
            + PUBTABLES_FULL_EXTRA
        )
    raise ValueError(profile)


def download_pubtables(
    profile: str,
    *,
    extract: bool,
    pubtables_images: str,
) -> dict:
    dest = DATA_ROOT / "pubtables-1m" / "archives"
    files = pubtables_files_for_profile(profile, pubtables_images=pubtables_images)
    downloaded: List[str] = []
    for name in files:
        if (dest / name).is_file():
            _log(f"  skip (exists): {name}")
            downloaded.append(name)
            continue
        _log(f"  download: {name}")
        hf_fetch(PUBTABLES_REPO, name, dest)
        downloaded.append(name)

    extracted_to: Optional[str] = None
    if extract:
        unpack_root = DATA_ROOT / "pubtables-1m" / "extracted"
        script = dest.parent / "extract_structure_dataset.sh"
        for arc in downloaded:
            p = dest / arc
            if p.suffixes == [".tar", ".gz"] or p.name.endswith(".tar.gz"):
                sub = unpack_root / p.name.replace(".tar.gz", "")
                if sub.exists() and any(sub.iterdir()):
                    continue
                extract_targz(p, unpack_root)
        extracted_to = str(unpack_root)
        _log(
            "  Подсказка: полная раскладка папок как у Microsoft — "
            f"запустите extract_structure_dataset.sh из {dest} (Git Bash / WSL)."
        )

    return {
        "repo": PUBTABLES_REPO,
        "profile": profile,
        "files": downloaded,
        "archives_dir": str(dest),
        "extracted": extracted_to,
    }


def download_unimer(
    profile: str,
    *,
    extract: bool,
    extract_unimer: str = "none",
) -> dict:
    dest = DATA_ROOT / "unimer" / "archives"
    files = ["UniMER-Test.zip"]
    if profile in ("train", "full", "balanced"):
        files.append("UniMER-1M.zip")

    got: List[str] = []
    for name in files:
        target = dest / name
        if target.is_file():
            _log(f"  skip (exists): {name}")
        else:
            _log(f"  download: {name}")
            hf_fetch(UNIMER_REPO, name, dest)
        got.append(name)

    out_dirs: List[str] = []
    mode = extract_unimer.lower()
    if extract and mode != "none":
        unpack = DATA_ROOT / "unimer" / "extracted"
        for name in got:
            if mode == "test" and name == "UniMER-1M.zip":
                _log(f"  skip extract (режим test): {name} — zip уже в archives/")
                continue
            if mode == "train" and name == "UniMER-Test.zip":
                continue
            zpath = dest / name
            out = unpack / name.replace(".zip", "")
            if _unimer_extract_done(out, name):
                _log(f"  skip extract (готово): {name}")
            else:
                extract_zip(zpath, out)
            out_dirs.append(str(out))
        if mode == "test" and any(n == "UniMER-1M.zip" for n in got):
            _log(
                "  UniMER-1M: только архив. Распаковка ~1M PNG — отдельно: "
                "python scripts/extract_unimer_train.py"
            )

    return {
        "repo": UNIMER_REPO,
        "profile": profile,
        "files": got,
        "archives_dir": str(dest),
        "extracted_dirs": out_dirs,
        "layout_hint": {
            "train": "extracted/UniMER-1M/{images,train.txt}",
            "test": "extracted/UniMER-Test/{spe,cpe,sce,hwe}/",
        },
    }


def download_publaynet(profile: str, *, max_samples: int) -> dict:
    """
    PubLayNet на HF ~104 GB. В quick/train экспортируем N страниц локально.
    В full — snapshot в кэш HF (долго и тяжело).
    """
    out = DATA_ROOT / "publaynet"
    if profile == "full":
        from huggingface_hub import snapshot_download

        _log("  PubLayNet full: snapshot_download (может занять часы)...")
        path = snapshot_download(
            repo_id=PUBLAYNET_REPO,
            repo_type="dataset",
            local_dir=str(out / "hf_snapshot"),
            local_dir_use_symlinks=False,
        )
        return {"repo": PUBLAYNET_REPO, "mode": "full", "path": path}

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("pip install datasets") from exc

    if profile == "quick":
        n_train, n_val = min(max_samples, 500), min(max_samples // 5, 100)
    elif profile == "balanced":
        n_train = min(max_samples, 2000)
        n_val = min(max_samples // 5, 400)
    else:
        n_train, n_val = min(max_samples, 5000), min(max_samples // 5, 500)

    meta = {"repo": PUBLAYNET_REPO, "mode": "export", "splits": {}}
    for split_name, limit in (("train", n_train), ("validation", n_val)):
        _log(f"  PubLayNet export {split_name}: до {limit} примеров...")
        split_dir = out / "export" / split_name
        ann_path = split_dir / "annotations.jsonl"
        if ann_path.is_file() and len(list(split_dir.glob("*.jpg"))) >= limit * 0.9:
            _log(f"  skip export {split_name} (уже есть)")
            meta["splits"][split_name] = {"dir": str(split_dir), "skipped": True}
            continue

        split_dir.mkdir(parents=True, exist_ok=True)
        ds = load_dataset(PUBLAYNET_REPO, split=split_name, streaming=True)
        count = 0
        with ann_path.open("w", encoding="utf-8") as annf:
            for row in ds:
                if count >= limit:
                    break
                img = row["image"]
                img_id = row.get("id", count)
                fname = f"{img_id}.jpg"
                img_path = split_dir / fname
                if not img_path.is_file():
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img.save(img_path, quality=92)

                record = {
                    "id": img_id,
                    "file_name": fname,
                    "width": row.get("width"),
                    "height": row.get("height"),
                    "annotations": row.get("annotations"),
                }
                annf.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                if count % 50 == 0:
                    _log(f"    {split_name}: {count}/{limit}")

        meta["splits"][split_name] = {"dir": str(split_dir), "count": count}
    return meta


def download_trocr_weights() -> dict:
    """Не датасет: базовые веса TrOCR для EN (RU — после своего train)."""
    from huggingface_hub import snapshot_download

    models_dir = ROOT / "models" / "hf_pretrained"
    en_dir = models_dir / "trocr-base-printed"
    if (en_dir / "config.json").is_file():
        _log("  skip trocr-base-printed")
        return {"trocr_en": str(en_dir), "skipped": True}

    path = snapshot_download(
        repo_id="microsoft/trocr-base-printed",
        local_dir=str(en_dir),
        local_dir_use_symlinks=False,
    )
    return {"trocr_en": path}


def update_manifest(section: str, payload: dict) -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    data = {}
    if MANIFEST.is_file():
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data[section] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    MANIFEST.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"Manifest: {MANIFEST}")


def resolve_profile_options(args: argparse.Namespace) -> argparse.Namespace:
    policy = PROFILE_POLICY[args.profile]
    if getattr(args, "pubtables_images", "auto") in (None, "auto"):
        args.pubtables_images = policy["pubtables_images"]
    if args.publaynet_samples < 0:
        args.publaynet_samples = policy["publaynet_samples"]
    if getattr(args, "extract_unimer", "auto") == "auto":
        args.extract_unimer = policy.get("unimer_extract", "test") if args.extract else "none"
    elif not args.extract:
        args.extract_unimer = "none"
    args._policy = policy  # type: ignore[attr-defined]
    return args


def parse_datasets(arg: str) -> List[str]:
    key = arg.strip().lower()
    if key == "all":
        return ["unimer", "pubtables", "publaynet", "trocr"]
    return [x.strip().lower() for x in arg.split(",") if x.strip()]


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Скачивание датасетов translator_ocr")
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_POLICY.keys()),
        default="balanced",
        help="balanced: ~12–20 GB по сложности блоков; full: весь PubTables 100+ GB",
    )
    parser.add_argument(
        "--datasets",
        default="all",
        help="unimer | pubtables | publaynet | trocr | all (через запятую)",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Распаковать zip/tar.gz (UniMER: см. --extract-unimer; balanced = только Test)",
    )
    parser.add_argument(
        "--extract-unimer",
        choices=("auto", "none", "test", "train", "all"),
        default="auto",
        help="auto: test для balanced; train/all — полная распаковка 1M (долго, часы)",
    )
    parser.add_argument(
        "--publaynet-samples",
        type=int,
        default=-1,
        help="Страниц PubLayNet (экспорт). -1 = из профиля (balanced: 2000)",
    )
    parser.add_argument(
        "--pubtables-images",
        choices=("auto", "none", "structure-test", "test", "val", "eval", "all"),
        default="auto",
        help="auto из профиля; structure-test: кропы таблиц без 7 GB страниц",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Только список файлов без скачивания",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    args = resolve_profile_options(args)

    _ensure_hf()
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    selected = parse_datasets(args.datasets)
    policy = args._policy  # type: ignore[attr-defined]
    if policy.get("auto_trocr") and "trocr" not in selected and args.datasets.strip().lower() == "all":
        selected.append("trocr")

    _log(f"Корень данных: {DATA_ROOT}")
    _log(f"Профиль: {args.profile} (~{policy['est_gb']} GB) — {policy['rationale']}")
    _log(f"PubTables images: {args.pubtables_images}, PubLayNet pages≈{args.publaynet_samples}")
    _log(f"Наборы: {selected}")

    if args.dry_run:
        if "pubtables" in selected:
            _log("PubTables files:")
            for f in pubtables_files_for_profile(
                args.profile, pubtables_images=args.pubtables_images
            ):
                note = ""
                if "Detection_Images" in f:
                    note = "  # полные страницы, ~7+ GB"
                _log(f"  {f}{note}")
        if "unimer" in selected:
            incl = PROFILE_POLICY[args.profile].get("unimer_1m", False)
            _log("UniMER: UniMER-Test.zip" + (", UniMER-1M.zip" if incl else ""))
        return 0

    if shutil.which("hf") is None:
        _log(
            "Подсказка: CLI `hf auth login` при ошибках 401 на gated-датасетах."
        )

    try:
        import hf_transfer  # noqa: F401

        if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "1").lower() not in ("0", "false", "no"):
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    except ImportError:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        _log("hf_transfer не установлен — HF без fast transfer (pip install hf_transfer).")

    results = {}
    try:
        if "unimer" in selected:
            _log("\n=== UniMER ===")
            results["unimer"] = download_unimer(
                args.profile,
                extract=args.extract,
                extract_unimer=args.extract_unimer,
            )
            update_manifest("unimer", results["unimer"])

        if "pubtables" in selected:
            _log("\n=== PubTables-1M ===")
            results["pubtables"] = download_pubtables(
                args.profile,
                extract=args.extract,
                pubtables_images=args.pubtables_images,
            )
            update_manifest("pubtables", results["pubtables"])

        if "publaynet" in selected:
            _log("\n=== PubLayNet ===")
            results["publaynet"] = download_publaynet(
                args.profile, max_samples=args.publaynet_samples
            )
            update_manifest("publaynet", results["publaynet"])

        if "trocr" in selected:
            _log("\n=== TrOCR weights (EN base) ===")
            results["trocr"] = download_trocr_weights()
            update_manifest("trocr", results["trocr"])

    except KeyboardInterrupt:
        _log("\nПрервано. Частичные файлы остаются в archives/ — перезапуск догружает.")
        return 130

    _log("\nГотово.")
    _log(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())