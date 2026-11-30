"""Create a compact Computer Modern comparison of reported validation RankIC."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
OUTPUT = HERE / 'output'
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(HERE / '.cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


def main():
    chinese_path = DATA / 'chinese_validation_comparison.json'
    us_summary_path = DATA / 'sp500_development_summary.json'
    chinese = json.loads(chinese_path.read_text())
    us_summary = json.loads(us_summary_path.read_text())

    # Chinese original: mean across three seeds at the checkpoint selected by
    # validation IC. The seed values are retained for a faithful points plot.
    cn_aggregate = next(x for x in chinese['aggregates']
                        if x['width'] == 128 and x['checkpoint'] == 'best_validation_IC')
    cn_seeds = sorted((x for x in chinese['per_seed'] if x['width'] == 128),
                      key=lambda x: x['seed'])
    cn_values = [x['best_validation']['RankIC'] for x in cn_seeds]

    # US development uses two completed neural seeds per fold; fold means are
    # averaged equally, matching the study's equal-year aggregation.
    us_rows = [x for x in us_summary['rows'] if x['candidate'] == 'dense']
    folds = sorted({str(x['fold']) for x in us_rows}, key=int)
    us_values = [float(np.mean([x['valid']['RankIC'] for x in us_rows
                                if str(x['fold']) == fold])) for fold in folds]
    if len(cn_values) != 3 or len(folds) != 3:
        raise ValueError('Expected three CSI300 seeds and three S&P folds')
    for fold in folds:
        seeds = [x['seed'] for x in us_rows if str(x['fold']) == fold]
        if len(seeds) != 2 or len(set(seeds)) != 2:
            raise ValueError(f'Expected two distinct completed seeds for fold {fold}')
    if not np.isfinite(cn_values + us_values).all():
        raise ValueError('Nonfinite plotted RankIC')
    us_mean = float(np.mean(us_values))
    us_std = float(np.std(us_values, ddof=0))

    cm = Path(matplotlib.get_data_path()) / 'fonts/ttf/cmr10.ttf'
    if not cm.exists():
        raise FileNotFoundError('Matplotlib Computer Modern cmr10.ttf unavailable')
    font_manager.fontManager.addfont(str(cm))
    family = font_manager.FontProperties(fname=str(cm)).get_name()
    ink, grid = '#292D32', '#E3E3E3'
    # Deep blue and vermilion keep strong contrast in color and grayscale.
    colors = {'Chinese original': '#0072B2', 'S&P 500 adaptation': '#D55E00'}
    plt.rcParams.update({
        'font.family': family, 'font.size': 19, 'mathtext.fontset': 'cm',
        'axes.labelsize': 20, 'xtick.labelsize': 18, 'ytick.labelsize': 17,
        'legend.fontsize': 16, 'text.color': ink, 'axes.labelcolor': ink,
        'xtick.color': ink, 'ytick.color': ink, 'axes.unicode_minus': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'pdf.fonttype': 42,
    })

    fig, ax = plt.subplots(figsize=(6.0, 3.4), layout='constrained')
    positions = [0, 1]
    values = [cn_values, us_values]
    labels = ['CSI 300', 'S&P 500']
    for pos, label, vals in zip(positions, labels, values):
        color = colors['Chinese original' if label == 'CSI 300' else 'S&P 500 adaptation']
        vals = np.asarray(vals, dtype=float)
        offsets = np.linspace(-0.055, 0.055, len(vals))
        ax.scatter(pos + offsets, vals, s=48, color=color, edgecolors='white',
                   linewidths=.7, zorder=3)
        ax.plot([pos - .13, pos + .13], [vals.mean(), vals.mean()],
                color=ink, linewidth=2.8, zorder=4)
    ax.axhline(0, color='#777777', linewidth=.65, linestyle='--', zorder=1)
    ax.set_xlim(-.45, 1.45)
    ax.set_ylim(-.04, .14)
    ax.set_yticks([-.04, 0, .04, .08, .12])
    ax.set_xticks(positions, labels)
    ax.set_ylabel('Validation RankIC')
    ax.tick_params(axis='both', width=1.0, length=6, color=ink, direction='out')
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_linewidth(1.0)
        ax.spines[side].set_color(ink)
    ax.grid(axis='y', color=grid, linewidth=.65)
    ax.grid(axis='x', visible=False)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], linestyle='none', marker='o', color=colors['Chinese original'],
               markersize=8, label='CSI 300'),
        Line2D([], [], linestyle='none', marker='o', color=colors['S&P 500 adaptation'],
               markersize=8, label='S&P 500'),
        Line2D([], [], color=ink, linewidth=1.5, label='Mean'),
    ]
    ax.legend(handles=handles, frameon=True, loc='upper right',
              bbox_to_anchor=(1.0, 1.0), borderaxespad=.05,
              facecolor='white', edgecolor='none', framealpha=1.0,
              handlelength=1.45, labelspacing=.45, handletextpad=.55,
              borderpad=.22, markerscale=1.15)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT / 'sp500_vs_csi300_validation.pdf'
    png_path = OUTPUT / 'sp500_vs_csi300_validation.png'
    fig.savefig(pdf_path, bbox_inches='tight')
    fig.savefig(png_path, dpi=400, bbox_inches='tight')
    plt.close(fig)

    manifest = {
        'font': family, 'font_file': cm.name, 'raster_dpi': 400,
        'axes': 'Validation RankIC; higher indicates stronger daily cross-sectional ranking correlation.',
        'sources': {
            'chinese_validation_summary': {
                'path': str(chinese_path.relative_to(HERE)),
                'sha256': hashlib.sha256(chinese_path.read_bytes()).hexdigest(),
                'width': 128, 'selection': 'best validation IC',
                'n_seeds': len(cn_values), 'rankic_values': cn_values,
                'dates': 54, 'period': 'Q2 2020', 'market': 'CSI 300',
            },
            'sp500_development_summary': {
                'path': str(us_summary_path.relative_to(HERE)),
                'sha256': hashlib.sha256(us_summary_path.read_bytes()).hexdigest(),
                'candidate': 'dense MASTER', 'folds': folds,
                'completed_seeds_per_fold': 2,
                'fold_mean_rankic': us_values, 'equal_fold_mean': us_mean,
                'fold_mean_population_std': us_std,
                'market': 'S&P 500',
            },
        },
        'limits': ('Descriptive cross-study validation comparison, not a matched experiment. '
                   'Chinese is three seed scores on Q2 2020; S&P is an equal-fold mean '
                   'of 2020–2022 development results with two completed seeds per fold. '
                   'Different universes, folds, data pipelines, and aggregation. Error bars '
                   'are not shown; seed points and S&P fold means are individual observations.'),
    }
    (OUTPUT / 'figure_sources.json').write_text(
        json.dumps(manifest, indent=2) + '\n')
    caption = (
        'Validation RankIC for dense MASTER on CSI 300 and its S&P 500 adaptation. '
        'Blue points show three CSI 300 seed results at the checkpoint selected by '
        'validation IC, averaged over 54 dates in Q2 2020. Orange points show equal-fold '
        'means for the S&P 500 dense model across 2020–2022, with two completed seeds '
        'per fold; the horizontal mark is the equal-fold mean. This is a descriptive '
        'cross-study comparison: markets, data pipelines, folds, and aggregation differ, '
        'so the plotted values do not isolate a market effect or establish statistical '
        'significance. Neither series is a portfolio-return measure.\n'
    )
    (OUTPUT / 'caption.txt').write_text(caption)
    (HERE / 'caption.txt').write_text(caption)
    print(f'Wrote {pdf_path.name} and {png_path.name}')


if __name__ == '__main__':
    main()
