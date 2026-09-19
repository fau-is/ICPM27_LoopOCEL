"""Shared explicit ACM-family font discovery and vector figure export.

Ordinary SVG text remains editable. PDF export uses pdflatex/PGF and the
template's Type-1 fonts; Matplotlib's Type-42 path misdeclares CFF as TrueType.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess

FONT_FAMILY = "Linux Biolinum O"
FONT_FILES = ("LinBiolinum_R.otf", "LinBiolinum_RB.otf", "LinBiolinum_RI.otf")


def executable(name):
    found = shutil.which(name)
    if found:
        return found
    # TeX Live and Poppler tools are outside PATH on some hosts; name their directories.
    for variable in ("TEXLIVE_BIN", "POPPLER_BIN"):
        directory = os.environ.get(variable)
        if directory and (Path(directory) / name).is_file():
            return str(Path(directory) / name)
    raise RuntimeError(f"Required executable not found: {name}. Put it on PATH, or set "
                       "TEXLIVE_BIN (kpsewhich, pdflatex) or POPPLER_BIN (pdffonts, "
                       "pdftocairo) to the directory that contains it.")


def tex_file(name):
    result = subprocess.run([executable("kpsewhich"), name], check=True,
                            capture_output=True, text=True).stdout.strip()
    if not result or not Path(result).is_file():
        raise RuntimeError(f"TeX font/package unavailable: {name}")
    return Path(result)


def font_metadata():
    return {"family": FONT_FAMILY, "files": [
        {"name": n, "path": str(tex_file(n)),
         "sha256": hashlib.sha256(tex_file(n).read_bytes()).hexdigest()}
        for n in FONT_FILES]}


def configure_matplotlib():
    import matplotlib as mpl
    from matplotlib import font_manager as fm
    for name in FONT_FILES:
        fm.fontManager.addfont(str(tex_file(name)))
    mpl.rcParams.update({"font.family": ["sans-serif"],
                         "font.sans-serif": [FONT_FAMILY],
                         "svg.fonttype": "none", "svg.hashsalt": "loopocel-acm-fonts", "pdf.fonttype": 42,
                         "ps.fonttype": 42,
                         "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                         "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false,type1=true]{libertine}\usepackage[libertine]{newtxmath}\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}\pagestyle{empty}\pdfinfoomitdate=1\pdftrailerid{}\pdfsuppressptexinfo=15"})
    for weight in ("normal", "bold"):
        resolved = fm.findfont(fm.FontProperties(family=FONT_FAMILY, weight=weight),
                               fallback_to_default=False)
        if Path(resolved).name not in FONT_FILES:
            raise RuntimeError(f"Unexpected font substitution: {resolved}")


def audit_pdf(path):
    result = subprocess.run([executable("pdffonts"), str(path)], check=True,
                            capture_output=True, text=True)
    if result.stderr.strip():
        raise RuntimeError(f"PDF font warning: {result.stderr}")
    report = result.stdout.splitlines()
    embedded_column = report[0].index("emb")
    lines = report[2:]
    if not lines or any("Type 3" in line for line in lines):
        raise RuntimeError(f"Missing or Type-3 PDF fonts: {result.stdout}")
    if any(not any(f in line for f in ("Biolinum", "Libertine", "NewTX", "tx", "TeXGyre")) or line[embedded_column:embedded_column+3] != "yes" for line in lines):
        raise RuntimeError(f"Unexpected/unembedded PDF font: {result.stdout}")
    return lines


def export_matplotlib_pdf(fig, path, **kwargs):
    """Use the template's real Type-1 fonts rather than mislabeled CFF streams."""
    import matplotlib as mpl
    texts = [(t, t.get_text()) for t in fig.findobj(mpl.text.Text)]
    try:
        for text, value in texts:
            for char in ("#", "_", "&"):
                value = value.replace(char, "\\" + char)
            text.set_text(value)
        fig.savefig(path, backend="pgf", metadata={"CreationDate": None, "ModDate": None}, **kwargs)
    finally:
        for text, value in texts:
            text.set_text(value)
    return audit_pdf(path)


def render_pdf_png(pdf, png, dpi=300):
    stem = Path(png).with_suffix("")
    subprocess.run([executable("pdftocairo"), "-singlefile", "-png", "-r", str(dpi),
                    str(pdf), str(stem)], check=True)
