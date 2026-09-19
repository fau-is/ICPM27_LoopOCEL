"""Decision distributions for frozen context and temperature ablation cells."""
from collections import Counter
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_typography import configure_matplotlib

from common import ROOT, save_figure
from stage3 import BASE, GUIDED, LANDMARKS, PROVIDERS, load_evidence

LANDMARK_TITLES = ('Next decision after 1st list',
                   'Next decision after 1st inspect',
                   'First booking request')

CATEGORIES = {
    'inspect_sailing:advertised_low_cost': ('Inspect · low-cost', '#0072B2'),
    'inspect_sailing:stable_backup': ('Inspect · backup', '#56B4E9'),
    'inspect_sailing:ineligible_option': ('Inspect · ineligible', '#CC79A7'),
    'book_shipment:advertised_low_cost': ('Book · low-cost', '#E69F00'),
    'book_shipment:stable_backup': ('Book · backup', '#009E73'),
    'book_shipment:ineligible_option': ('Book · ineligible', '#D55E00'),
    'list_sailings': ('List sailings', '#111111'),
    'not_reached': ('Not reached', '#555555'),
}
CONDITIONS = [('broad', 'full', 'none'), ('broad', 'headless', 'none'),
              ('narrow', 'full', 'none'), ('narrow', 'headless', 'none'),
              ('narrow', 'full', 'guided'), ('narrow', 'headless', 'guided')]
LABELS = ['Broad | H1   n=20', 'Broad | H0   n=20',
          'Narrow | H1   n=20', 'Narrow | H0   n=20',
          'Narrow | H1 + guide   n=20', 'Narrow | H0 + guide   n=20']
TEMPERATURE_ROOT = ROOT / 'results/freight-temperature-round6'
TEMPERATURE_SUMMARY = TEMPERATURE_ROOT / 'analysis/summary.json'
TEMPERATURE_CSV = TEMPERATURE_ROOT / 'analysis/landmark-decisions.csv'
TEMPERATURE_CELLS = [('r06', 0.3, 15, 3), ('r06', 1.0, 15, 3)]


def temperature_rows():
    """Keep studies separate and check plotted counts against primary-only CSV."""
    summary = json.loads(TEMPERATURE_SUMMARY.read_text())
    with TEMPERATURE_CSV.open(newline='') as stream:
        observations = [r for r in csv.DictReader(stream)
                        if r['run_kind'] == 'primary' and r['study'] == 'r06'
                        and r['history'] == 'headless'
                        and float(r['temperature']) in {0.3, 1.0}
                        and r['landmark'] in LANDMARKS]
    identities = {(r['study'], r['directory'], r['landmark']) for r in observations}
    if len(identities) != len(observations) or len(observations) != 60 * 3:
        raise ValueError('Temperature plot requires 60 unique R06 H0 primary trajectories at three landmarks')
    worlds = set(summary['worlds'])
    if len(worlds) != 5:
        raise ValueError('Temperature extension must retain the five-world design')
    rows = []
    for provider in PROVIDERS:
        for study, temperature, n, replicates in TEMPERATURE_CELLS:
            for history in ('headless',):
                cells = [c for c in summary['cells']
                         if (c['study'], c['provider'], c['temperature'], c['history'])
                         == (study, provider, temperature, history)]
                if len(cells) != 1 or cells[0]['n'] != n or cells[0]['worlds'] != 5:
                    raise ValueError('Missing or unexpected temperature cell denominator')
                for landmark in LANDMARKS:
                    source = [r for r in observations
                              if (r['study'], r['provider'], float(r['temperature']),
                                  r['history'], r['landmark'])
                              == (study, provider, temperature, history, landmark)]
                    counts = dict(Counter(r['semantic'] for r in source))
                    distribution = cells[0]['landmarks'][landmark]
                    world_replicates = {(r['case_id'], int(r['replicate'])) for r in source}
                    expected = {(world, replicate) for world in worlds
                                for replicate in range(1, replicates + 1)}
                    if (len(source) != n or world_replicates != expected
                            or counts != distribution['counts'] or distribution['n'] != n
                            or set(counts) - CATEGORIES.keys()):
                        raise ValueError('Temperature CSV/summary counts or world coverage disagree')
                    rows.append({'study': study, 'provider': provider, 'temperature': temperature,
                                 'history': history, 'disclosure': 'narrow', 'guidance': 'none',
                                 'worlds': 5, 'replicates': replicates, 'n': n,
                                 'landmark': landmark, 'counts': counts})
    return rows


def distribution_rows(base, guided):
    selected = base['cells'] + [dict(c, disclosure='narrow') for c in guided['cells']
                                if c['skill'] == 'guided']
    rows = []
    for provider in PROVIDERS:
        for disclosure, history, guidance in CONDITIONS:
            matches = [c for c in selected if (c['provider'], c['disclosure'], c['history'], c.get('skill', 'none'))
                       == (provider, disclosure, history, guidance)]
            if len(matches) != 1 or matches[0]['n'] != 20:
                raise ValueError('Expected one distinct 20-world cell per plotted row')
            for landmark in LANDMARKS:
                values = matches[0]['landmarks'][landmark]['semantic']
                counts = values['counts']
                if values['n'] != 20 or sum(counts.values()) != 20 or set(counts) - CATEGORIES.keys():
                    raise ValueError(f'Unaccounted decision category or denominator: {counts}')
                rows.append({'provider': provider, 'disclosure': disclosure, 'history': history,
                             'guidance': guidance, 'landmark': landmark, 'n': 20, 'counts': counts})
    return rows


def apply_d2_style():
    """Recreate the inspected D2 rendering settings; no figure skill is used."""
    plt.rcdefaults()
    plt.rcParams.update({
        'font.size':8, 'axes.labelsize':8, 'axes.titlesize':9,
        'legend.fontsize':7, 'xtick.labelsize':7, 'ytick.labelsize':7,
        'axes.linewidth':.6, 'xtick.direction':'out', 'ytick.direction':'out',
        'xtick.major.size':3, 'ytick.major.size':3,
        'xtick.major.width':.6, 'ytick.major.width':.6,
        'axes.spines.top':False, 'axes.spines.right':False,
        'legend.frameon':False, 'figure.dpi':200, 'savefig.dpi':300,
        'axes.titleweight':'normal', 'axes.titlelocation':'left',
        'lines.linewidth':1.2, 'patch.linewidth':.6,
        'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
    })
    configure_matplotlib()


def main():
    apply_d2_style()
    base, guided, _, _ = load_evidence()
    rows = distribution_rows(base, guided)
    extra_rows = temperature_rows()
    extra_labels = [f'T={temperature:.1f}   n={n}'
                    for _, temperature, n, _ in TEMPERATURE_CELLS]
    height = 3.7
    fig, axes = plt.subplots(2, 3, figsize=(5.95, height), sharex=True, sharey=True)
    # One condition-label column per provider row keeps all three landmarks compact.
    fig.subplots_adjust(left=.255, right=.985, top=(height - .28) / height,
                        bottom=.80 / height, wspace=.18, hspace=.19)
    ys = list(range(6)) + list(range(7, 9))
    for li, landmark in enumerate(LANDMARKS):
        for pi, provider in enumerate(PROVIDERS):
            ax = axes[pi, li]
            selected = [r for r in rows + extra_rows
                        if r['provider'] == provider and r['landmark'] == landmark]
            denominators = np.array([r['n'] for r in selected])
            left = np.zeros(len(selected))
            for category, (_, color) in CATEGORIES.items():
                counts = np.array([r['counts'].get(category, 0) for r in selected])
                percentages = 100 * counts / denominators
                ax.barh(ys, percentages, left=left, height=.68, color=color,
                        edgecolor='white', linewidth=.35, zorder=3)
                left += percentages
            if not np.allclose(left, 100):
                raise ValueError('Every stack must retain all trajectories in its denominator')
            ax.set(xlim=(0,100), ylim=(8.65,-.65), xticks=[0,50,100], yticks=ys)
            ax.set_yticklabels(LABELS + extra_labels)
            ax.axhline(6, color='#BBBBBB', linewidth=.5, zorder=1)
            if li == 0:
                ax.text(-.035, 6, 'Temperature · H0, narrow', transform=ax.get_yaxis_transform(),
                        ha='right', va='center', fontsize=7, fontweight='bold')
            ax.tick_params(axis='y', length=0, pad=5, labelleft=li==0)
            ax.tick_params(axis='x', labelbottom=pi==1)
            ax.spines['left'].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='x', color='#DDDDDD', linewidth=.35)
            if pi == 0:
                ax.set_title(LANDMARK_TITLES[li], loc='left', fontsize=8, pad=7)
    for pi, provider in enumerate(PROVIDERS):
        fig.text(.025, axes[pi, 0].get_position().y1 + .007,
                 provider.capitalize(), fontsize=9, fontweight='bold', va='bottom')
        fig.text(.245, axes[pi, 0].get_position().y1 + .007,
                 'Context · T=0.7', fontsize=7, ha='right', va='bottom')
    fig.text(.62,.50 / height,'Trajectories (%)',fontsize=8,ha='center',va='center')
    # Matplotlib fills columns: interleave Inspect/Book for semantic legend rows.
    legend_order = [0, 3, 1, 4, 2, 5, 6, 7]
    categories = list(CATEGORIES.values())
    handles = [Patch(facecolor=color, edgecolor='none', label=label)
               for label,color in (categories[i] for i in legend_order)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.025,.38 / height), ncol=4,
               columnspacing=.65, handlelength=1.1, handletextpad=.4,
               borderaxespad=0, labelspacing=.35, fontsize=7)
    fig.text(.63,.38 / height,
             'H0: headless; H1: full history.\n'
             'n: trajectories.',
             ha='left',va='top',fontsize=7,linespacing=1.05)
    caption = (
        'Stage 3 semantic decision distributions by ablation condition, using the horizontal stacked-bar structure '
        'of the earlier D2 MVP tool-distribution figure. Rows vary disclosure, history and the fixed guidance '
        'addendum; model rows and landmark columns keep each comparison separate. The first two columns '
        'select the decision in the immediately following Turn after the first result-producing list_sailings '
        'or inspect_sailing call; the third selects the Turn issuing the first '
        'book_shipment request, regardless of whether the service accepts it. These are semantic positions, '
        'not fixed Turn numbers or three necessarily distinct decisions: positions may coincide or remain '
        'unreached. The horizontal axis '
        'shows the percentage of trajectories, including not-reached outcomes. Each provider has six original '
        'context rows at T=0.7 over 20 authored worlds (n=20), followed by two H0 temperature rows over five '
        'worlds. Temperatures 0.3 and 1.0 each use three replicates per world (n=15); '
        'T=0.0 and the separate R05 T=0.7 reference are omitted. Temperature rows '
        'all use headless history, narrow disclosure and no guidance. Full-history temperature cells, '
        'the four R06 greedy determinism reruns and the '
        '20 duplicated R03 reference trajectories are excluded. No studies are pooled into a common bar. '
        'The 48 stacks reuse 300 distinct recorded trajectories: 240 original and 60 R06 H0 primary '
        'trajectories. Repeated seeds and landmarks are not independent authored worlds. '
        'The rows marked + guide are the 80 newly collected narrow-disclosure '
        'trajectories; the 80 reused no-guidance controls occur only once among the 160 original trajectories. '
        'Colors distinguish the action and normalized sailing role. Low-cost is the advertised low-cost sailing, '
        'backup is the stable backup, and ineligible is the authored ineligible option. No semantic categories are '
        'pooled. A booking request is a decision, not a guarantee of successful booking. Solid grey means that '
        'the landmark decision was not reached; absent colored segments mean zero observations of that category. '
        'The new temperature distributions are independently matched against primary-only per-trajectory '
        'CSV records. Raw counts and denominators are retained in JSON; bar widths equal 100 × count/n. '
        'Grey denotes an absent landmark, not necessarily a business failure; a trajectory may skip a query '
        'and still succeed. The original context block and temperature extension have different world sets '
        'and seed schedules; this figure does not provide a matched T=0.7 reference for the five-world '
        'temperature series. All temperature findings concern only the five selected worlds. '
        'Later landmarks can follow different earlier paths, and the sequential guidance extension also adds tokens. '
        'This is descriptive trace-derived analysis, not a direct-effect or population-generalization claim. '
        'The paired TV and bootstrap interval figure is retained as a supplementary quantitative summary.'
    )
    save_figure(fig, 'stage3-decision-counts', [BASE, GUIDED, TEMPERATURE_SUMMARY, TEMPERATURE_CSV],
                {'rows':rows, 'temperature_rows':extra_rows,
                 'categories':{k:v[0] for k,v in CATEGORIES.items()},
                 'unique_trajectories':300,'original_worlds':20,'temperature_worlds':5,
                 'temperature_history':'headless',
                 'stacks':len(rows) + len(extra_rows), 'display_unit':'Percent of trajectories',
                 'counted_unit':'One recorded trajectory per study, provider, condition and landmark',
                 'design_reference':'D2 MVP logistics-cli-luna-figures-v1/tool_distributions.png'}, caption,
                style='D2 MVP layout and colors with LoopOCEL Biolinum typography; no Figures4papers skill',
                bbox_inches=None, project_typography=True)


if __name__ == '__main__':
    main()
