from __future__ import annotations

from app.pipeline.types import DocumentResult, PageResult, RegionClass


def assemble_latex(doc: DocumentResult, source_lang: str = "ru") -> str:
    lang_opt = "russian" if source_lang == "ru" else "english"
    lines = [
        "\\documentclass{article}",
        "\\usepackage[T2A]{fontenc}",
        "\\usepackage[utf8]{inputenc}",
        f"\\usepackage[{lang_opt}]{{babel}}",
        "\\usepackage{amsmath}",
        "\\usepackage{graphicx}",
        "\\begin{document}",
    ]
    for page in doc.pages:
        lines.append(f"% --- page {page.page_index + 1} ---")
        ordered = _reading_order(page)
        for item in ordered:
            lines.append(item)
        lines.append("\\newpage")
    if lines[-1] == "\\newpage":
        lines.pop()
    lines.append("\\end{document}")
    return "\n".join(lines)


def _reading_order(page: PageResult) -> list[str]:
    entries: list[tuple[int, int, str]] = []

    for block in page.text_blocks:
        y = block.bbox.y
        if block.cls == RegionClass.TITLE:
            entries.append((y, 0, f"\\section*{{{_tex_escape(block.text)}}}"))
        else:
            entries.append((y, 1, _tex_escape(block.text)))

    for block in page.formula_blocks:
        entries.append((block.bbox.y, 2, f"\\[{block.latex.strip()}\\]"))

    for block in page.table_blocks:
        entries.append((block.bbox.y, 3, block.latex))

    for block in page.figure_blocks:
        aid = block.asset_id or "unknown"
        entries.append(
            (
                block.bbox.y,
                4,
                "\\begin{figure}[h]\n"
                f"\\centering\n"
                f"\\includegraphics[width=0.8\\linewidth]{{{aid}.png}}\n"
                "\\end{figure}",
            )
        )

    entries.sort(key=lambda t: (t[0], t[1]))
    return [e[2] for e in entries]


def _tex_escape(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "#": r"\#",
        "$": r"\$",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
    }
    out = text
    for src, dst in repl.items():
        out = out.replace(src, dst)
    return out


def document_to_json(doc: DocumentResult) -> dict:
    return {
        "source_lang": doc.source_lang,
        "page_count": doc.page_count,
        "pages": [
            {
                "page_index": p.page_index,
                "ocr_language": p.ocr_language,
                "width": p.width,
                "height": p.height,
                "blocks": _page_blocks_json(p),
            }
            for p in doc.pages
        ],
        "assets": doc.assets,
    }


def _page_blocks_json(page: PageResult) -> list[dict]:
    items: list[dict] = []
    for tb in page.text_blocks:
        items.append(
            {
                "type": tb.cls.value,
                "text": tb.text,
                "bbox": tb.bbox.to_list(),
                "confidence": tb.confidence,
            }
        )
    for fb in page.formula_blocks:
        items.append(
            {
                "type": "formula",
                "latex": fb.latex,
                "bbox": fb.bbox.to_list(),
                "confidence": fb.confidence,
            }
        )
    for tb in page.table_blocks:
        items.append(
            {
                "type": "table",
                "latex": tb.latex,
                "bbox": tb.bbox.to_list(),
            }
        )
    for fg in page.figure_blocks:
        items.append(
            {
                "type": "figure",
                "asset_id": fg.asset_id,
                "bbox": fg.bbox.to_list(),
            }
        )
    return items