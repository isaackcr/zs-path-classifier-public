#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

FPR_TARGET = 0.10
FNR_TARGET = 0.01
ZOOM_XLIM = (0, 0.18)
ZOOM_YLIM = (0, 0.08)
COLORS = {
    'KY OncoID':'#333333',
    'Gemma-4-E4B':'#0072B2',
    'Qwen3.5-4B':'#E69F00',
    'Nemotron-3-Nano-4B':'#009E73',
    'MedGemma-1.5-4B':'#CC79A7',
}
MARKERS = {
    'Operational':'P',
    'Threshold':'X',
    'No thinking':'s',
    'Thinking':'o',
    'Thinkingx5':'D',
    'Thinking*':'o',
}

def parse_bool(x):
    return str(x or '').strip().lower() in {'true','1','yes','y'}

def fam_config(row):
    raw = row['model'].strip()
    if raw.startswith('KY OncoID'):
        m = re.search(r'threshold-([^)]+)', raw)
        return 'KY OncoID', ('Threshold ' + m.group(1) if m else 'Operational')
    if raw == 'gemma-4-E4B-it':
        fam = 'Gemma-4-E4B'
    elif raw == 'Qwen3.5-4B':
        fam = 'Qwen3.5-4B'
    elif raw.startswith('NVIDIA-Nemotron'):
        fam = 'Nemotron-3-Nano-4B'
    elif raw == 'medgemma-1.5-4b-it':
        return 'MedGemma-1.5-4B', 'Thinking*'
    else:
        fam = raw
    if str(row.get('Repeats','')).strip() == '5':
        return fam, 'Thinkingx5'
    if parse_bool(row.get('Initial Thinking')):
        return fam, 'Thinking'
    return fam, 'No thinking'

def load(csv_path):
    pts = []
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            tn, fp, fn, tp = [int(float(row[k])) for k in ['TN','FP','FN','TP']]
            fam, cfg = fam_config(row)
            pts.append({
                'fam':fam, 'cfg':cfg, 'tn':tn,'fp':fp,'fn':fn,'tp':tp,
                'fpr': fp/(tn+fp), 'fnr': fn/(tp+fn),
            })
    return pts

def marker(cfg):
    if cfg.startswith('Threshold'):
        return MARKERS['Threshold']
    return MARKERS.get(cfg, 'o')

def label(p, short=False):
    if p['fam'] == 'KY OncoID':
        if p['cfg'] == 'Operational': return 'KY\noperational' if short else 'KY OncoID\noperational'
        return 'KY threshold\n' + p['cfg'].split()[-1]
    cfg = p['cfg'].replace('Thinkingx5', 'Thinking$\\times$5')
    return (p['fam'].replace('-4-E4B','').replace('-3-Nano-4B','') + '\n' + cfg)

# manual data-coordinate label positions, tuned for this 13-row table.
MAIN_LABELS = {
    ('Gemma-4-E4B','No thinking'):(0.038,0.223,'left','center'),
    ('Qwen3.5-4B','No thinking'):(0.035,0.136,'left','center'),
    ('Nemotron-3-Nano-4B','No thinking'):(0.050,0.350,'left','center'),
    ('MedGemma-1.5-4B','Thinking*'):(0.488,0.130,'right','bottom'),
    ('KY OncoID','Operational'):(0.165,0.035,'left','bottom'),
}
INSET_LABELS = {
    ('Qwen3.5-4B','Thinking'):(0.010,0.062,'left','top'),
    ('Gemma-4-E4B','Thinking'):(0.044,0.043,'left','top'),
    ('Nemotron-3-Nano-4B','Thinking'):(0.080,0.066,'left','top'),
    ('Qwen3.5-4B','Thinkingx5'):(0.056,0.023,'right','bottom'),
    ('Gemma-4-E4B','Thinkingx5'):(0.095,0.031,'left','center'),
    ('KY OncoID','Threshold 0.9945'):(0.124,0.052,'left','bottom'),
    ('KY OncoID','Threshold 0.989681'):(0.140,0.052,'left','top'),
    ('Nemotron-3-Nano-4B','Thinkingx5'):(0.176,0.023,'right','top'),
}

def add_target(ax):
    ax.add_patch(Rectangle((0,0), FPR_TARGET, FNR_TARGET, facecolor='#eeeeee', edgecolor='#888888', hatch='////', linewidth=0.4, zorder=0))
    ax.axvline(FPR_TARGET, linestyle=(0,(4,3)), color='#555555', linewidth=0.9, zorder=1)
    ax.axhline(FNR_TARGET, linestyle=(0,(4,3)), color='#555555', linewidth=0.9, zorder=1)

def draw(ax, pts, size=55):
    for p in pts:
        c = COLORS.get(p['fam'], '#777777')
        face = 'white' if p['fam'] == 'KY OncoID' else c
        m = marker(p['cfg'])
        ax.scatter(p['fpr'], p['fnr'], s=size, marker=m, facecolor=face, edgecolor='#333333', linewidth=0.75, zorder=5)
        if p['fam']=='Gemma-4-E4B' and p['cfg']=='Thinkingx5':
            ax.scatter(p['fpr'], p['fnr'], s=size*2.8, marker='*', facecolor=c, edgecolor='black', linewidth=0.8, zorder=8)

def annot(ax, p, pos, selected=False):
    x,y,ha,va = pos
    text = label(p)
    if selected:
        text = (
            'Gemma Thinking$\\times$5\n'
            f"FPR {p['fpr']:.2%}; FNR {p['fnr']:.2%}"
        )
    c = COLORS.get(p['fam'],'#777777')
    ax.annotate(text, xy=(p['fpr'], p['fnr']), xytext=(x,y), textcoords='data', ha=ha, va=va,
                fontsize=6.5 if not selected else 6.7, fontweight='bold' if selected else 'normal',
                arrowprops=dict(arrowstyle='->' if selected else '-', color=c, linewidth=0.55),
                bbox=(dict(boxstyle='round,pad=0.18', fc='white', ec=c, lw=0.6, alpha=0.98) if selected else None), zorder=10)


def add_zoom_guides(fig, ax, axins, xlim=ZOOM_XLIM, ylim=ZOOM_YLIM):
    """Draw the source zoom box and connector lines to the inset."""
    ax.add_patch(Rectangle((xlim[0], ylim[0]),
                           xlim[1] - xlim[0], ylim[1] - ylim[0],
                           facecolor='none', edgecolor='#777777',
                           linestyle=(0, (2, 2)), linewidth=0.75,
                           zorder=3))

    connector_style = dict(color='#777777', linewidth=0.7,
                           linestyle=(0, (2, 2)), alpha=0.95,
                           zorder=4, clip_on=False)

    # Connect the top corners of the zoomed source region to the lower
    # corners of the inset. This makes the inset read as a magnified view
    # rather than as a separate panel.
    for xyA, xyB in [
        ((xlim[0], ylim[1]), (0, 0)),
        ((xlim[1], ylim[1]), (1, 0)),
    ]:
        con = ConnectionPatch(xyA=xyA, coordsA='data', axesA=ax,
                              xyB=xyB, coordsB='axes fraction', axesB=axins,
                              **connector_style)
        fig.add_artist(con)

def make(csv_path, stem):
    pts = load(csv_path)
    plt.rcParams.update({'font.size':7.8, 'pdf.fonttype':42, 'ps.fonttype':42, 'font.sans-serif':['Arial','Helvetica','DejaVu Sans']})
    fig, ax = plt.subplots(figsize=(7.4,5.15))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.17, top=0.98)
    add_target(ax); draw(ax, pts)
    for p in pts:
        key=(p['fam'], p['cfg'])
        if key in MAIN_LABELS:
            annot(ax, p, MAIN_LABELS[key])
    xmax=max(max(p['fpr'] for p in pts)*1.08,0.55)
    ymax=max(max(p['fnr'] for p in pts)*1.08,0.41)
    ax.set(xlim=(0,xmax), ylim=(0,ymax), xlabel='False-positive rate (FPR)', ylabel='False-negative rate (FNR)')
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(True, color='#dddddd', linewidth=0.45, linestyle=':'); ax.set_axisbelow(True)
    ax.text(FPR_TARGET, ymax*0.99, 'FPR target: 10%', ha='center', va='top', fontsize=6.3, bbox=dict(fc='white', ec='none', pad=0.5))
    ax.text(xmax*0.99, FNR_TARGET, 'FNR target: 1%', ha='right', va='bottom', fontsize=6.3, bbox=dict(fc='white', ec='none', pad=0.5))
    axins = inset_axes(ax, width='53%', height='53%', loc='upper right', borderpad=0.85)
    add_target(axins); inset_pts=[p for p in pts if p['fpr']<=ZOOM_XLIM[1] and p['fnr']<=ZOOM_YLIM[1]]; draw(axins, inset_pts, size=38)
    for p in inset_pts:
        key=(p['fam'], p['cfg'])
        if key in INSET_LABELS:
            annot(axins, p, INSET_LABELS[key], selected=(key==('Gemma-4-E4B','Thinkingx5')))
    axins.set(xlim=ZOOM_XLIM, ylim=ZOOM_YLIM)
    axins.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); axins.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axins.tick_params(labelsize=5.8, pad=1)
    axins.grid(True, color='#e2e2e2', linewidth=0.4, linestyle=':')
    add_zoom_guides(fig, ax, axins)
    # Compact marker key
    handles=[Line2D([0],[0], marker=MARKERS['Operational'], linestyle='none', markerfacecolor='white', markeredgecolor='#333333', markersize=5.2, label='Operational'),
             Line2D([0],[0], marker=MARKERS['Threshold'], linestyle='none', markerfacecolor='white', markeredgecolor='#333333', markersize=5.2, label='Threshold'),
             Line2D([0],[0], marker=MARKERS['No thinking'], linestyle='none', markerfacecolor='white', markeredgecolor='#333333', markersize=5.2, label='No thinking'),
             Line2D([0],[0], marker=MARKERS['Thinking'], linestyle='none', markerfacecolor='white', markeredgecolor='#333333', markersize=5.2, label='Thinking'),
             Line2D([0],[0], marker=MARKERS['Thinkingx5'], linestyle='none', markerfacecolor='white', markeredgecolor='#333333', markersize=5.2, label='Thinking$\\times$5'),
             Line2D([0],[0], marker='*', linestyle='none', markerfacecolor='white', markeredgecolor='#333333', markersize=7, label='Selected')]
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5,0.015), fontsize=6.4, title='Inference configuration (marker)', title_fontsize=6.7)
    stem=Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight', pad_inches=0.03, facecolor='white')
    fig.savefig(stem.with_suffix('.png'), dpi=600, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig)
    print(stem.with_suffix('.pdf'))
    print(stem.with_suffix('.png'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('csv_file')
    ap.add_argument('--output-stem', default=None,
                    help='Output path without extension. Default: Fig/fpr_fnr_operating_points if Fig/ exists, otherwise fpr_fnr_operating_points in the current directory.')
    args=ap.parse_args()
    if args.output_stem is None:
        default_stem = Path('Fig/fpr_fnr_operating_points') if Path('Fig').exists() else Path('fpr_fnr_operating_points')
    else:
        default_stem = Path(args.output_stem)
    make(args.csv_file, default_stem)
