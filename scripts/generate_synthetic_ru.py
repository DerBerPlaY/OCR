"""Синтетические строки русского научного текста для дообучения TrOCR.

Шрифты: Times New Roman и Computer Modern Unicode (CMU Serif).
Искажения по ТЗ: шум, размытие, небольшой поворот, перспектива.
Часть строк остаётся чистой — так модель видит и печать, и «скан».

    python scripts/generate_synthetic_ru.py --train 2000 --val 200
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "datasets" / "synthetic_ru"
CMU = ROOT / "data" / "fonts" / "cmunrm.ttf"
TIMES = Path(r"C:\Windows\Fonts\times.ttf")
TIMES_BOLD = Path(r"C:\Windows\Fonts\timesbd.ttf")

NOUNS = [
    "метод", "алгоритм", "модель", "документ", "формула", "таблица", "рисунок",
    "текст", "статья", "результат", "эксперимент", "оценка", "ошибка", "символ",
    "строка", "страница", "признак", "образ", "классификатор", "выбор", "термин",
    "перевод", "контекст", "словарь", "ячейка", "заголовок", "абзац", "сноска",
    "график", "ось", "коэффициент", "матрица", "вектор", "функция", "интеграл",
    "предел", "ряд", "теорема", "доказательство", "гипотеза", "выборка", "скан",
]
ADJS = [
    "научный", "печатный", "русский", "численный", "линейный", "точный",
    "экспериментальный", "локальный", "полный", "краткий", "исходный", "целевой",
    "структурный", "текстовый", "графический", "табличный", "формульный",
    "средний", "минимальный", "относительный", "статистический", "базовый",
]
VERBS = [
    "показывает", "описывает", "снижает", "измеряет", "сравнивает", "содержит",
    "задаёт", "определяет", "улучшает", "проверяет", "строит", "выделяет",
]
TAILS = [
    "на тестовой выборке",
    "для печатного документа",
    "в научной статье",
    "после предобработки",
    "по метрике CER",
    "без ручной правки",
    "на изображении страницы",
    "для русского текста",
]

# Буквы, которых мало в обычных словах, явно попадают в короткие строки.
ALPHABET_LINES = [
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
    "Рисунок 1. Зависимость ошибки от числа эпох.",
    "Таблица 2. Сравнение CER и WER.",
    "См. формулу (3) и рис. 4.",
    "Научная статья",
    "Теория и методы распознавания образов",
]


def _fonts() -> list[Path]:
    found = [p for p in (TIMES, TIMES_BOLD, CMU) if p.is_file()]
    if not found:
        raise SystemExit("Нет шрифтов: times.ttf или data/fonts/cmunrm.ttf")
    return found


def _sentence(rng: random.Random) -> str:
    if rng.random() < 0.08:
        return rng.choice(ALPHABET_LINES)
    noun = rng.choice(NOUNS)
    adj = rng.choice(ADJS)
    verb = rng.choice(VERBS)
    tail = rng.choice(TAILS)
    kind = rng.randrange(4)
    if kind == 0:
        text = f"{adj.capitalize()} {noun} {verb} {tail}."
    elif kind == 1:
        n = rng.randint(1, 12)
        text = f"Рис. {n}. {adj.capitalize()} {noun} {verb} {rng.choice(NOUNS)}."
    elif kind == 2:
        value = rng.choice(["0,07", "3,14", "80%", "12", "0.15"])
        text = f"{noun.capitalize()} равен {value} {tail}."
    else:
        text = f"В работе {verb} {adj} {noun}, см. табл. {rng.randint(1, 6)}."
    return text


def _render(text: str, font_path: Path, rng: random.Random) -> np.ndarray:
    size = rng.randint(28, 42)
    font = ImageFont.truetype(str(font_path), size=size)
    probe = Image.new("RGB", (8, 8), "white")
    draw = ImageDraw.Draw(probe)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    pad_x, pad_y = rng.randint(8, 24), rng.randint(6, 16)
    width = max(32, right - left + pad_x * 2)
    height = max(32, bottom - top + pad_y * 2)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    ink = rng.randint(0, 35)
    draw.text((pad_x - left, pad_y - top), text, font=font, fill=(ink, ink, ink))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def _degrade(image: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.45:
        return image
    out = image
    h, w = out.shape[:2]
    if rng.random() < 0.7:
        angle = rng.uniform(-3.0, 3.0)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out = cv2.warpAffine(
            out, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)
        )
    if rng.random() < 0.55:
        j = 0.035
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32(
            [
                [rng.uniform(0, j) * w, rng.uniform(0, j) * h],
                [w - rng.uniform(0, j) * w, rng.uniform(0, j) * h],
                [w - rng.uniform(0, j) * w, h - rng.uniform(0, j) * h],
                [rng.uniform(0, j) * w, h - rng.uniform(0, j) * h],
            ]
        )
        warp = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(out, warp, (w, h), borderValue=(255, 255, 255))
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.7:
        sigma = rng.uniform(4, 14)
        noise = np.random.default_rng(rng.randrange(2**31)).normal(0, sigma, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def _write_split(split: str, count: int, rng: random.Random, fonts: list[Path]) -> None:
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    labels = OUT / f"{split}.jsonl"
    with labels.open("w", encoding="utf-8") as handle:
        for index in range(count):
            text = _sentence(rng)
            image = _degrade(_render(text, rng.choice(fonts), rng), rng)
            name = f"{index:06d}.png"
            cv2.imwrite(str(folder / name), image)
            handle.write(
                json.dumps({"file": f"{split}/{name}", "text": text}, ensure_ascii=False)
                + "\n"
            )
            if (index + 1) % 500 == 0 or index + 1 == count:
                print(f"  {split} {index + 1}/{count}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--val", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    fonts = _fonts()
    print("шрифты:", ", ".join(p.name for p in fonts), flush=True)
    rng = random.Random(args.seed)
    _write_split("train", args.train, rng, fonts)
    _write_split("val", args.val, rng, fonts)
    print(f"готово: {OUT}", flush=True)


if __name__ == "__main__":
    main()
