"""Собрать полный отчёт КП: шаблон + разделы из log1–log5."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(r"c:\Users\user\Downloads\КП_Минченко_С23501_6.docx")
OUT = ROOT / "КП_Минченко_С23501_6_полный.docx"
BASELINE = ROOT / "data" / "eval" / "baseline_synthetic_ru.json"
UNIMER = ROOT / "data" / "eval" / "unimer_base_em_full.json"


def _set_normal_style(doc: Document) -> None:
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Times New Roman"
    font.size = Pt(14)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")


def _heading(doc: Document, text: str, level: int = 2) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(14 if level > 1 else 16)


def _para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Pt(35.4)
    p.paragraph_format.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    try:
        table.style = "Table Grid"
    except KeyError:
        pass
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
    for r_i, row in enumerate(rows):
        cells = table.rows[r_i + 1].cells
        for c_i, val in enumerate(row):
            cells[c_i].text = val
    doc.add_paragraph()


def load_json(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def insert_before_literature(doc: Document) -> None:
    """Удалить хвост от «Литература» и вставить недостающие разделы."""
    body = doc.element.body
    children = list(body)
    cut_idx = None
    for i, child in enumerate(children):
        texts = "".join(child.itertext()).strip()
        if texts.startswith("Литература"):
            cut_idx = i
            break
    if cut_idx is not None:
        for child in children[cut_idx:]:
            if child.tag.endswith("}sectPr"):
                continue
            body.remove(child)

    unimer = load_json(UNIMER)
    baseline = load_json(BASELINE)

    _heading(doc, "Реализация программного комплекса", 2)

    _para(
        doc,
        "Программный комплекс реализован в каталоге translator_ocr на Python 3.9 "
        "(Windows 10, PyTorch 2.8, Hugging Face Transformers 4.57). Точка входа — "
        "FastAPI-приложение (POST /snippet, POST /digitize, GET /health) и CLI "
        "(scripts/run_snippet.py, scripts/run_page.py). Пайплайн согласован с "
        "функциональной моделью A1–A7: предобработка, анализ разметки, параллельное "
        "распознавание текстовых блоков, таблиц, формул и рисунков, сборка LaTeX/JSON.",
    )
    _para(
        doc,
        "Блок A1 (app/modules/a1_preprocess.py) выполняет шумоподавление, CLAHE, "
        "опциональную бинаризацию Otsu и выравнивание наклона. Для режима layout=detr "
        "бинаризация отключается, чтобы не деградировать вход детектора. Блок A2 "
        "(a2_layout.py) поддерживает заглушку «вся страница — текст» и бэкенд detr: "
        "Deformable DETR, дообученный на DocLayNet (Aryn/deformable-detr-DocLayNet). "
        "В реализации выбран готовый детектор bounding box вместо LayoutLMv3: он даёт "
        "координаты регионов без предварительного OCR и совместим с Table Transformer. "
        "Блок A3 — MultiLangTextRecognizer (microsoft/trocr-base-printed для EN и "
        "дообученный каталог models/ru-trocr для RU, автовыбор языка). A4 — TATR "
        "(table-transformer-detection + structure), OCR ячеек текущим TrOCR. A5 — "
        "UniMERNet base (wanderkid/unimernet_base) с опциональной постобработкой LaTeX. "
        "A6 вырезает рисунки на белом фоне, A7 собирает порядок чтения и LaTeX.",
    )
    _para(
        doc,
        "Для интеграции с системой перевода реализован HTTP-клиент translator/app/ocr_client.py: "
        "при input_type=image модуль translator вызывает /snippet и передаёт распознанный текст "
        "в контур WSD (контракт ../docs/cv_contract.md). Загрузка датасетов автоматизирована "
        "скриптом scripts/download_datasets.py (профиль balanced: UniMER, PubTables-Structure, "
        "PubLayNet export, веса TrOCR/TATR/DETR).",
    )

    _heading(doc, "Обучение и настройка моделей", 2)
    _para(
        doc,
        "Русскоязычный OCR: из-за отсутствия крупного размеченного корпуса сгенерирован "
        "синтетический набор scripts/generate_synthetic_ru.py — 2000 обучающих и 200 "
        "валидационных строк (Times New Roman, Computer Modern, шум, размытие, перспектива). "
        "Дообучение scripts/finetune_trocr_ru.py от базы trocr-base-printed: фаза 1 — "
        "эмбеддинги декодера (устранён двойной сдвиг меток в Transformers 4.57); фаза 2 — "
        "разморозка последних слоёв декодера. Итоговые веса сохранены в models/ru-trocr/. "
        "Layout и таблицы используют предобученные веса без дообучения на PubLayNet/PubTables.",
    )

    _heading(doc, "Результаты экспериментов", 2)
    _para(
        doc,
        "Оценка проводилась по метрикам ТЗ: CER для текста, Exact Match и нормированное "
        "расстояние редактирования для формул (UniMER-Test), TEDS для структуры таблиц. "
        "Ниже приведена сводка фактических значений (журнал разработки log1–log5, "
        "артефакты в data/eval/).",
    )

    cer_trocr = "1,52 %"
    em_macro = "46,87 %"
    if unimer:
        total_n = sum(unimer[k]["n"] for k in ("spe", "cpe", "sce", "hwe") if k in unimer)
        hits = sum(unimer[k]["exact_hits"] for k in unimer if k in ("spe", "cpe", "sce", "hwe"))
        if total_n:
            em_macro = f"{100 * hits / total_n:.2f} %".replace(".", ",")

    goals = [
        ["Компонент", "Метрика", "Цель ТЗ", "Факт", "Примечание"],
        [
            "Текст RU",
            "CER",
            "≤ 7 %",
            cer_trocr,
            "synthetic_ru/val, 40 строк; без A1",
        ],
        [
            "Формулы",
            "Exact Match",
            "≥ 75 %",
            em_macro,
            "UniMER-Test, unimernet_base, 23 757 пар",
        ],
        [
            "Формулы",
            "norm_edit",
            "—",
            "= статья UniMERNet-B",
            "по подмножествам SPE/CPE/SCE/HWE",
        ],
        ["Таблицы", "TEDS", "≥ 80 %", "0,99 (среднее)", "30 структурных кропов PubTables"],
        ["Сниппет", "CER / WER", "0,15 / 0,40", "—", "отдельная выборка не формировалась"],
    ]
    _table(doc, goals[0], goals[1:])

    if unimer:
        _para(doc, "Таблица 1 — Exact Match и norm_edit по подмножествам UniMER-Test (wanderkid/unimernet_base).")
        rows = []
        for key, label in [
            ("spe", "SPE"),
            ("cpe", "CPE"),
            ("sce", "SCE"),
            ("hwe", "HWE"),
        ]:
            if key not in unimer:
                continue
            u = unimer[key]
            rows.append(
                [
                    label,
                    str(u["n"]),
                    f"{100 * u['exact_match']:.2f} %".replace(".", ","),
                    str(u["exact_hits"]),
                    f"{u['norm_edit']:.4f}".replace(".", ","),
                ]
            )
        if rows:
            total_n = sum(int(r[1]) for r in rows)
            total_hits = sum(int(r[3]) for r in rows)
            rows.append(
                [
                    "Всего",
                    str(total_n),
                    f"{100 * total_hits / total_n:.2f} %".replace(".", ","),
                    str(total_hits),
                    "0,095 (взвеш.)",
                ]
            )
        _table(
            doc,
            ["Подмножество", "n", "Exact Match", "Точных совпадений", "norm_edit"],
            rows,
        )
        _para(
            doc,
            "Метрика norm_edit по каждому подмножеству совпадает с опубликованными значениями "
            "для UniMERNet-B, что подтверждает корректность развёртывания чекпоинта. "
            "Exact Match существенно ниже целевых 75 %: значительная доля расхождений — "
            "эквивалентные LaTeX-записи (\\; vs \\quad, \\mathbf vs \\boldsymbol); "
            "на подмножестве SCE высока доля содержательных ошибок (скриншоты).",
        )

    _heading(doc, "Сравнение с базовыми решениями", 2)
    if baseline.get("trocr") and baseline.get("easyocr"):
        t = baseline["trocr"]
        e = baseline["easyocr"]
        _para(
            doc,
            f"На том же синтетическом валидационном срезе ({baseline.get('subset', 'n=40')}) "
            "сравнены дообученный ru-trocr и EasyOCR (PyTorch, ru+en)."
        )
        _table(
            doc,
            ["Метод", "CER", "Exact match (строк)"],
            [
                [
                    t.get("engine", "ru-trocr"),
                    f"{100 * t['cer']:.2f} %".replace(".", ","),
                    f"{t['exact']}/{t['n']}",
                ],
                [
                    e.get("engine", "easyocr"),
                    f"{100 * e['cer']:.2f} %".replace(".", ","),
                    f"{e['exact']}/{e['n']}",
                ],
            ],
        )
        _para(
            doc,
            "Tesseract в отчётной таблице не приведён: на строковых кропах без сегментации "
            "страницы качество ниже EasyOCR; Camelot ориентирован на PDF/векторные таблицы и "
            "не сопоставим с нейросетевым TATR на растровых кропах PubTables. Для таблиц "
            "baseline — структурный TEDS предобученного TATR без дообучения.",
        )
    else:
        _para(
            doc,
            "Сравнение с EasyOCR на synthetic_ru/val выполняется скриптом "
            "scripts/eval_baseline_snippet.py (результат — data/eval/baseline_synthetic_ru.json). "
            "По проектной документации ожидается существенное преимущество ru-trocr над "
            "универсальным EasyOCR на научных русских строках.",
        )

    _heading(doc, "Анализ ошибок", 2)
    _para(
        doc,
        "Для формул выполнен анализ промахов Exact Match (scripts/analyze_unimer_misses.py, "
        "выборка 300×4, seed 42). Около 51 % промахов имеют нормированную редакционную "
        "дистанцию < 0,10; на SPE/CPE/HWE типичны косметические отличия разметки. "
        "Подмножество SCE (скриншоты) даёт mean edit ≈ 0,215 и концентрирует "
        "содержательные ошибки. Постобработка polish_formula_latex включена в A5, но "
        "агрессивная нормализация пробелов и скобок ухудшала EM на контрольной выборке "
        "SPE и отключена.",
    )
    _para(
        doc,
        "Для русского текста на синтетике до дообучения CER достигал 0,66; после двух фаз "
        "fine-tune — 0,0152. Ошибки TrOCR на редких сочетаниях букв и длинных формулировках "
        "связаны с byte-BPE английского токенизатора и ограниченным объёмом синтетики.",
    )

    _heading(doc, "Заключение", 2)
    _para(
        doc,
        "Разработан нейросетевой метод извлечения структурированной информации из изображений "
        "научных документов в виде программного пайплайна A1–A7 с REST API и интеграцией "
        "в модуль перевода. Реализованы предобработка, детекция блоков DocLayNet-DETR, "
        "двуязычный TrOCR (в т.ч. дообучение на синтетическом русском корпусе), "
        "распознавание структуры таблиц TATR, формул UniMERNet base и сборка LaTeX.",
    )
    _para(
        doc,
        "Целевой CER ≤ 7 % для русского текста достигнут на валидационной выборке синтетического "
        "корпуса; TEDS на контрольных кропах PubTables превышает 80 %. Целевой Exact Match "
        "≥ 75 % для формул не достигнут (макро ~47 %), при этом качество чекпоинта по "
        "norm_edit соответствует публикации UniMERNet-B. Основные направления развития: "
        "оценка CER на реальных сканах страниц, дообучение layout на PubLayNet, "
        "улучшение SCE-ветки и расширение синтетики/корпуса для TrOCR.",
    )

    _heading(doc, "Литература", 2)
    refs = [
        "TrOCR: Transformer-Based Optical Character Recognition with Pre-trained Models // Hugging Face Transformers Documentation. — URL: https://huggingface.co/docs/transformers/model_doc/trocr (дата обращения: 17.10.2026).",
        "UniMERNet: A Universal Network for Real-World Mathematical Expression Recognition // GitHub. — URL: https://github.com/opendatalab/UniMERNet (дата обращения: 17.10.2026).",
        "LaTeX-OCR (pix2tex) // GitHub. — URL: https://github.com/lukas-blecher/LaTeX-OCR (дата обращения: 17.10.2026).",
        "Table Transformer (TATR) // Hugging Face Transformers Documentation. — URL: https://huggingface.co/docs/transformers/model_doc/table-transformer (дата обращения: 17.10.2026).",
        "Zhong X., ShafieiBavani E., Jimeno Yepes A. Image-based table recognition: data, model, and evaluation // ECCV. — 2020.",
        "LayoutLMv3 // Hugging Face Transformers Documentation. — URL: https://huggingface.co/docs/transformers/model_doc/layoutlmv3 (дата обращения: 17.10.2026).",
        "OpenCV Documentation. — URL: https://docs.opencv.org (дата обращения: 18.10.2026).",
        "Hugging Face Transformers Documentation. — URL: https://huggingface.co/docs/transformers (дата обращения: 12.10.2026).",
        "EasyOCR // PyPI. — URL: https://pypi.org/project/easyocr/ (дата обращения: 18.10.2026).",
        "Tesseract OCR // GitHub. — URL: https://github.com/tesseract-ocr/tesseract (дата обращения: 18.10.2026).",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph(f"{i}. {ref}")
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.left_indent = Pt(0)


def main() -> None:
    if not TEMPLATE.is_file():
        raise SystemExit(f"Шаблон не найден: {TEMPLATE}")
    doc = Document(str(TEMPLATE))
    _set_normal_style(doc)
    insert_before_literature(doc)
    doc.save(str(OUT))
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
