# LaTeX / JSON по сканам `test/1.jpg` … `8.jpg`

Пайплайн **A1–A7** (`scripts/run_page.py`), язык: RU для 1–6, EN для 7–8.

| Скан | LaTeX | JSON |
|------|-------|------|
| 1.jpg | `1.tex` | `1.json` |
| 2.jpg | `2.tex` | `2.json` |
| 3.jpg | `3.tex` | `3.json` |
| 4.jpg | `4.tex` | `4.json` |
| 5.jpg | `5.tex` | `5.json` |
| 6.jpg | `6.tex` | `6.json` |
| 7.jpg | `7.tex` | `7.json` |
| 8.jpg | `8.tex` | `8.json` |

Пересобрать всё:

```powershell
cd D:\Prog\NIR\translator_ocr
$env:OCR_TEXT_BACKEND="trocr"
$env:OCR_LAYOUT_BACKEND="detr"
$env:OCR_TABLE_BACKEND="tatr"
1..8 | ForEach-Object {
  $lang = if ($_ -in 7,8) { "en" } else { "ru" }
  python -u scripts/run_page.py "test\$_.jpg" --lang $lang `
    --out-tex "test\eval\latex\$_.tex" --out-json "test\eval\latex\$_.json"
}
```

### PDF

Установлен **MiKTeX** (pdflatex). Сборка всех `.tex` в этой папке:

```powershell
cd D:\Prog\NIR\translator_ocr
python scripts/build_tex_pdfs.py test/eval/latex
```

Один файл:

```powershell
python scripts/build_tex_pdfs.py test/eval/latex/7.tex
```

PDF появляются рядом с `.tex` (`1.pdf` … `8.pdf`). Лог ошибок: `N_build.log`.

**Рисунки:** A6 кладёт PNG в `assets` внутри JSON; при `run_page --out-tex` файлы `fig_*.png` пишутся **в ту же папку**, что и `.tex`. При сборке PDF `build_tex_pdfs.py` дочитывает их из соседнего `.json`, если PNG ещё нет.