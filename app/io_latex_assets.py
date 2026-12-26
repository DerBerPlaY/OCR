"""Экспорт PNG из JSON / DocumentResult (без циклического импорта с a7)."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.pipeline.types import DocumentResult


def export_assets(
    assets: list[dict[str, Any]],
    directory: Path,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for asset in assets:
        aid = asset.get("id")
        b64 = asset.get("base64")
        if not aid or not b64:
            continue
        name = aid if str(aid).endswith(".png") else f"{aid}.png"
        path = directory / name
        path.write_bytes(base64.b64decode(b64))
        written.append(path)
    return written


def export_document_assets(doc: "DocumentResult", directory: Path) -> list[Path]:
    return export_assets(doc.assets, directory)


def export_assets_from_json_file(json_path: Path, directory: Path | None = None) -> list[Path]:
    directory = directory or json_path.parent
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return export_assets(data.get("assets") or [], directory)