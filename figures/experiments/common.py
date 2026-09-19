"""Local Figures4papers conventions and auditable vector/raster export.

The style follows scientific-figure-making and figure-style. Keeping the small
rcParams adapter here makes figures reproducible without a private skill path.
"""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PALETTE = {'blue': '#0F4D92', 'blue_light': '#3775BA', 'teal': '#42949E',
           'violet': '#7653A3', 'grey': '#767676', 'light': '#CFCECE',
           'amber': '#A86B14', 'ink': '#272727'}


def apply_figure_style():
    """Three type sizes, open axes, editable SVG text, embedded PDF fonts."""
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 10,
        'legend.fontsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 0.8, 'axes.titlelocation': 'left',
        'axes.titleweight': 'normal', 'text.color': PALETTE['ink'],
        'axes.labelcolor': PALETTE['ink'], 'xtick.direction': 'out',
        'ytick.direction': 'out', 'legend.frameon': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'figure.dpi': 160, 'savefig.dpi': 300,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    })


def panel_title(ax, letter, title):
    ax.set_title(title, pad=12, loc='left')
    ax.text(-0.12, 1.06, letter, fontsize=11, weight='bold',
            ha='right', va='bottom', transform=ax.transAxes)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def geometry_check(fig):
    """Check visible text containment/overlaps and non-tick text/spine contact."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items, overlaps, outside = [], [], []
    hidden_ticks = set()
    for ax in fig.axes:
        if not ax.axison:
            hidden_ticks.update(ax.get_xticklabels() + ax.get_yticklabels())
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip() or text in hidden_ticks:
            continue
        box = text.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        items.append((text, box))
        if (box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.x1 + 1
                or box.y1 > fig.bbox.y1 + 1):
            outside.append(text.get_text())
    for i, (a, box_a) in enumerate(items):
        for b, box_b in items[i + 1:]:
            if box_a.overlaps(box_b):
                overlaps.append([a.get_text(), b.get_text()])
    spine_contacts = []
    for ax in fig.axes:
        if not ax.axison:
            continue
        ticks = set(ax.get_xticklabels(which='both') + ax.get_yticklabels(which='both'))
        for spine in ax.spines.values():
            if not spine.get_visible():
                continue
            box_s = spine.get_window_extent(renderer)
            for text, box_t in items:
                if text not in ticks and box_t.overlaps(box_s):
                    spine_contacts.append(text.get_text())
    return {'text_overlaps': overlaps, 'outside_canvas': outside,
            'text_spine_contacts': sorted(set(spine_contacts))}


def save_figure(fig, stem, sources, data, caption, *,
                style='Figures4papers / scientific-figure-making; local portable adapter',
                bbox_inches='tight', project_typography=False):
    """Export a figure and its numerical/source record; no experimental writes."""
    out = OUT / stem
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = {str(Path(p).resolve().relative_to(ROOT)): sha(p) for p in sources}
    checks = geometry_check(fig)
    if any(checks.values()):
        # A preview is useful to fix a failed layout, but no passing receipt.
        fig.savefig(out.with_suffix('.preview.png'), dpi=150)
        raise ValueError(f'{stem}: geometry checks failed: {checks}')
    typography = None
    if project_typography:
        sys.path.insert(0, str(ROOT / 'figures'))
        from figure_typography import export_matplotlib_pdf, render_pdf_png, font_metadata
        pdf_fonts = export_matplotlib_pdf(fig, out.with_suffix('.pdf'),
                                         bbox_inches=bbox_inches, pad_inches=.06)
        fig.savefig(out.with_suffix('.svg'), bbox_inches=bbox_inches, pad_inches=.06)
        render_pdf_png(out.with_suffix('.pdf'), out.with_suffix('.png'), dpi=300)
        typography = {'fonts': font_metadata(), 'pdf_font_resources': pdf_fonts,
                      'png_source': 'Finished PDF rendered by pdftocairo at 300 dpi',
                      'helper_sha256': sha(ROOT / 'figures/figure_typography.py')}
    else:
        for extension in ('pdf', 'svg', 'png'):
            fig.savefig(out.with_suffix('.' + extension), dpi=300,
                        bbox_inches=bbox_inches, pad_inches=0.06)
    exports = {out.with_suffix('.' + ext).name: sha(out.with_suffix('.' + ext))
               for ext in ('pdf', 'svg', 'png')}
    if inputs != {name: sha(ROOT / name) for name in inputs}:
        raise RuntimeError('Figure source changed during export')
    record = {'title': stem, 'caption': caption, 'data': data,
              'source_sha256': inputs, 'geometry_checks': checks,
              'exports_sha256': exports, 'matplotlib_version': matplotlib.__version__,
              'style': style,
              'script_sha256': {p.name: sha(p) for p in sorted(OUT.glob('*.py'))}}
    if typography:
        record['typography'] = typography
    out.with_suffix('.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    out.with_suffix('.preview.png').unlink(missing_ok=True)
    plt.close(fig)
    return record
