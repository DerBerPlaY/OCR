"""Сборка .tex → .pdf (pdflatex, MiKTeX/TeX Live)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.io_latex_assets import export_assets_from_json_file  # noqa: E402


def find_pdflatex() -> Path | None:
    exe = shutil.which("pdflatex")
    if exe:
        return Path(exe)
    candidates = [
        Path(os.environ.get("ProgramFiles", "")) / "MiKTeX/miktex/bin/x64/pdflatex.exe",
        Path(os.environ.get("LocalAppData", "")) / "Programs/MiKTeX/miktex/bin/x64/pdflatex.exe",
        Path("C:/texlive/2024/bin/windows/pdflatex.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def sanitize_tex(tex: Path) -> Path:
    """Подготовить .tex к pdfLaTeX: U+FFFD, отсутствующие рисунки, явные битые команды."""
    raw = tex.read_text(encoding="utf-8", errors="replace")
    cleaned = raw.replace("\ufffd", " ").replace("\u200b", "")
    work = tex.parent

    def _fig_path(m: re.Match) -> str:
        name = m.group(1)
        if (work / name).is_file():
            return m.group(0)
        return f"% missing figure: {name}"

    cleaned = re.sub(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",
        _fig_path,
        cleaned,
    )
    cleaned = re.sub(r"\( \\! \\V \\! j \)", r"(\\forall j)", cleaned)
    cleaned = cleaned.replace(r"\! \V", "V")
    patched = tex.with_suffix(".sanitized.tex")
    if cleaned == raw and not patched.is_file():
        return tex
    patched.write_text(cleaned, encoding="utf-8")
    return patched


def materialize_figures(tex: Path) -> None:
    js = tex.with_suffix(".json")
    if js.is_file():
        export_assets_from_json_file(js, tex.parent)


def compile_one(tex: Path, pdflatex: Path, passes: int = 2) -> Path | None:
    materialize_figures(tex)
    work = tex.parent
    src = sanitize_tex(tex)
    log = work / f"{tex.stem}_build.log"
    out_pdf = work / f"{tex.stem}.pdf"
    jobname = tex.stem
    if out_pdf.exists():
        try:
            out_pdf.unlink()
        except OSError:
            jobname = f"{tex.stem}__build"
            print(
                f"  (PDF {out_pdf.name} занят — пишу {jobname}.pdf; закройте просмотрщик)",
                file=sys.stderr,
            )
    env = os.environ.copy()
    env.setdefault("MIKTEX_ENABLE_INSTALLER", "1")
    ok = True
    lines: list[str] = []
    for i in range(passes):
        proc = subprocess.run(
            [
                str(pdflatex),
                "-interaction=nonstopmode",
                "-file-line-error",
                f"-jobname={jobname}",
                src.name,
            ],
            cwd=str(work),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        lines.append(f"--- pass {i + 1} exit {proc.returncode} ---\n")
        lines.append(proc.stdout or "")
        lines.append(proc.stderr or "")
        if proc.returncode != 0:
            ok = False
            break
    log.write_text("".join(lines), encoding="utf-8")
    pdf = work / f"{tex.stem}.pdf"
    if src != tex and src.is_file():
        src.unlink(missing_ok=True)
    built_pdf = work / f"{jobname}.pdf"
    if ok and built_pdf.is_file():
        if jobname != tex.stem:
            return built_pdf
        return out_pdf
    if "can't write on file" in "".join(lines).lower() or "i can't write on file" in "".join(
        lines
    ).lower():
        print(
            f"  подсказка: закройте {tex.stem}.pdf в просмотрщике и запустите снова",
            file=sys.stderr,
        )
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile .tex files to PDF via pdflatex")
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=ROOT / "test" / "eval" / "latex",
        help="Directory with .tex or a single .tex file",
    )
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args()

    pdflatex = find_pdflatex()
    if not pdflatex:
        print(
            "pdflatex not found. Install MiKTeX (winget install MiKTeX.MiKTeX) "
            "or TeX Live and retry.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if args.path.is_file() and args.path.suffix.lower() == ".tex":
        tex_files = [args.path]
    elif args.path.is_dir():
        tex_files = sorted(args.path.glob("*.tex"))
    else:
        print(f"Not a .tex file or directory: {args.path}", file=sys.stderr)
        raise SystemExit(1)

    if not tex_files:
        print("No .tex files found.", file=sys.stderr)
        raise SystemExit(1)

    print("Using", pdflatex)
    built: list[Path] = []
    failed: list[Path] = []
    for tex in tex_files:
        print(f"compile {tex.name} ...", flush=True)
        pdf = compile_one(tex, pdflatex, passes=args.passes)
        if pdf:
            built.append(pdf)
            print(f"  -> {pdf}")
        else:
            failed.append(tex)
            print(f"  FAIL (see {tex.parent / (tex.stem + '_build.log')})", file=sys.stderr)

    print(f"OK: {len(built)}/{len(tex_files)}")
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()