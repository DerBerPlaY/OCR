from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

# Базовый EN TrOCR с Hugging Face. Пока нет своего ru-trocr, тот же каталог
# закрывает и слот RU, чтобы backend=trocr не качал веса заново.
_HUB_TROCR_PRINTED = "microsoft/trocr-base-printed"
_HUB_LAYOUT = "Aryn/deformable-detr-DocLayNet"
_HUB_TATR_STRUCTURE = "microsoft/table-transformer-structure-recognition-v1.1-all"
_HUB_TATR_DETECTION = "microsoft/table-transformer-detection"
_MODELS_ROOT = Path(__file__).resolve().parents[1] / "models"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OCR_",
        env_file=".env",
        extra="ignore",
    )

    seed: int = 42
    device: str = "cpu"  # cpu | cuda

    # stub | trocr | easyocr | custom (custom = приоритет local paths)
    text_backend: str = "easyocr"
    # Высокие bbox DETR режем на строки перед OCR (важно для TrOCR).
    text_line_split: bool = True
    layout_backend: str = "stub"
    table_backend: str = "stub"
    formula_backend: str = "stub"

    trocr_model_en: str = "microsoft/trocr-base-printed"
    trocr_model_ru: str = "microsoft/trocr-base-printed"

    # Локальные дообученные веса (HuggingFace-формат): models/ru-trocr, models/en-trocr
    custom_model_path_en: Optional[str] = None
    custom_model_path_ru: Optional[str] = None

    layout_model: str = "Aryn/deformable-detr-DocLayNet"
    layout_score_threshold: float = 0.35
    table_structure_model: str = "microsoft/table-transformer-structure-recognition-v1.1-all"
    table_detection_model: str = "microsoft/table-transformer-detection"
    table_score_threshold: float = 0.6
    formula_model: str = ""
    formula_polish: bool = True
    language_default: str = "ru"
    auto_refine_per_crop: bool = False

    snippet_text_classes: tuple[str, ...] = ("text", "title", "list")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def _unimer_ready(directory: Path) -> bool:
    if not (directory / "config.json").is_file():
        return False
    names = (
        "unimernet_base.pth",
        "unimernet_small.pth",
        "unimernet_tiny.pth",
        "pytorch_model.pth",
    )
    return any((directory / name).is_file() for name in names)


def resolve_local_unimer(root: Path = _MODELS_ROOT) -> Optional[Path]:
    """base важнее tiny: отчётный EM считается на wanderkid/unimernet_base."""
    for name in ("unimernet_base", "unimernet_small", "unimernet_tiny"):
        directory = root / "hf_pretrained" / name
        if _unimer_ready(directory):
            return directory
    return None


def _weights_ready(directory: Path) -> bool:
    if not (directory / "config.json").is_file():
        return False
    return (directory / "model.safetensors").is_file() or (directory / "pytorch_model.bin").is_file()


def resolve_local_trocr_en(root: Path = _MODELS_ROOT) -> Optional[Path]:
    """Свой en-trocr важнее скачанного microsoft/trocr-base-printed."""
    finetuned = root / "en-trocr"
    if _weights_ready(finetuned):
        return finetuned
    pretrained = root / "hf_pretrained" / "trocr-base-printed"
    if _weights_ready(pretrained):
        return pretrained
    return None


def apply_local_model_defaults(settings: Settings) -> Settings:
    """Подставить локальные веса TrOCR, если путь в окружении не задан.

    Порядок для EN: ``models/en-trocr``, затем ``models/hf_pretrained/trocr-base-printed``.
    Для RU — только ``models/ru-trocr``. Пока своего RU нет, слот ``trocr_model_ru``
    указывает на те же локальные EN-веса (офлайн, без качества русского).
    ``OCR_TEXT_BACKEND`` не переключается: при ``stub`` нейросеть берётся только
    для языка, у которого появился custom path (см. ``build_lang_recognizer``).
    """
    updates: dict = {}
    if not settings.custom_model_path_ru:
        ru_dir = _MODELS_ROOT / "ru-trocr"
        if _weights_ready(ru_dir):
            updates["custom_model_path_ru"] = str(ru_dir)
    if not settings.custom_model_path_en:
        en_dir = resolve_local_trocr_en()
        if en_dir is not None:
            updates["custom_model_path_en"] = str(en_dir)

    en_path = updates.get("custom_model_path_en") or settings.custom_model_path_en
    if en_path and settings.trocr_model_en in ("", _HUB_TROCR_PRINTED):
        updates["trocr_model_en"] = en_path

    ru_custom = updates.get("custom_model_path_ru") or settings.custom_model_path_ru
    if (
        not ru_custom
        and en_path
        and settings.trocr_model_ru in ("", _HUB_TROCR_PRINTED)
    ):
        updates["trocr_model_ru"] = en_path

    layout_dir = _MODELS_ROOT / "hf_pretrained" / "doclaynet-detr"
    if _weights_ready(layout_dir) and settings.layout_model in ("", _HUB_LAYOUT):
        updates["layout_model"] = str(layout_dir)
    structure_dir = _MODELS_ROOT / "hf_pretrained" / "tatr-structure"
    if _weights_ready(structure_dir) and settings.table_structure_model in ("", _HUB_TATR_STRUCTURE):
        updates["table_structure_model"] = str(structure_dir)
    detection_dir = _MODELS_ROOT / "hf_pretrained" / "tatr-detection"
    if _weights_ready(detection_dir) and settings.table_detection_model in ("", _HUB_TATR_DETECTION):
        updates["table_detection_model"] = str(detection_dir)

    # Веса на диске включают детекторы, если бэкенд явно не задан.
    if "layout_backend" not in settings.model_fields_set and settings.layout_backend == "stub":
        if _weights_ready(layout_dir):
            updates["layout_backend"] = "detr"
    if "table_backend" not in settings.model_fields_set and settings.table_backend == "stub":
        if _weights_ready(structure_dir):
            updates["table_backend"] = "tatr"

    unimer_dir = resolve_local_unimer()
    if unimer_dir is not None and not settings.formula_model:
        updates["formula_model"] = str(unimer_dir)
    if "formula_backend" not in settings.model_fields_set and settings.formula_backend == "stub":
        if unimer_dir is not None:
            updates["formula_backend"] = "unimernet"

    # OCR_DEVICE в окружении или явный Settings(device=...) не трогаем.
    if "device" not in settings.model_fields_set and settings.device == "cpu":
        try:
            import torch

            if torch.cuda.is_available():
                updates["device"] = "cuda"
        except Exception:
            pass

    if updates:
        return settings.model_copy(update=updates)
    return settings