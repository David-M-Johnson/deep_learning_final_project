"""Build three focused RankIC figures from the committed result snapshot."""
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


def main():
    frame = pd.read_csv(HERE / 'completed_metrics.csv')
    cm = Path(matplotlib.get_data_path()) / 'fonts/ttf/cmr10.ttf'
    if not cm.exists():
        raise FileNotFoundError('Computer Modern cmr10.ttf unavailable')
    font_manager.fontManager.addfont(str(cm))
    family = font_manager.FontProperties(fname=str(cm)).get_name()
    plt.rcParams.update({
        'font.family': family, 'font.size': 17, 'mathtext.fontset': 'cm',
        'axes.unicode_minus': False, 'axes.formatter.use_mathtext': True,
        'axes.labelsize': 19,
        'xtick.labelsize': 16, 'ytick.labelsize': 18,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'text.color': '#292D32', 'axes.labelcolor': '#292D32',
        'xtick.color': '#292D32', 'ytick.color': '#292D32',
    })

    variants = [
        ('topk', 'Top-k methods vs. dense reproduction',
         ['Dense reproduction', 'Top-10', 'Top-50', 'Top-100', 'Top-150']),
        ('ranking', 'Ranking loss vs. dense reproduction',
         ['Dense reproduction', 'Ranking loss (0.1)', 'Ranking loss (0.5)', 'Ranking loss (1.0)']),
        ('temporal', 'Temporal recency vs. dense reproduction',
         ['Dense reproduction', 'Temporal recency']),
    ]
    colors = {
        'Dense reproduction': '#777777', 'Top-10': '#56B4E9',
        'Top-50': '#0072B2', 'Top-100': '#174A7E',
        'Top-150': '#6F4E7C', 'Ranking loss (0.1)': '#D55E00', 'Ranking loss (0.5)': '#E69F00', 'Ranking loss (1.0)': '#A65E00',
        'Temporal recency': '#009E73',
    }
    authors_checkpoint_rankic = 0.069103

    for suffix, title, methods in variants:
        fig_height = max(5.3, 1.0 * len(methods) + 1.35)
        fig, ax = plt.subplots(figsize=(8.0, fig_height))
        labels = []
        for i, method in enumerate(methods):
            values = frame.loc[frame.method == method, 'RankIC'].to_numpy(dtype=float)
            if len(values) == 0:
                raise ValueError(f'No RankIC observations found for {method}')
            mean = float(values.mean())
            n = len(values)
            sd = float(values.std(ddof=1)) if n > 1 else None
            labels.append(f'{method} (n={n})')
            ax.plot(mean, i, 'o', color=colors[method], markersize=8, zorder=5)
            if sd is not None:
                ax.errorbar(mean, i, xerr=sd, fmt='none', ecolor='#202020',
                            capsize=3, lw=1.3, zorder=4)
                value_label = f'{mean:.4f} $\\pm$ {sd:.4f}'
            else:
                value_label = f'{mean:.4f} $\\pm$ NA'
            ax.annotate(value_label, (mean, i), xytext=(0, 13),
                        textcoords='offset points', ha='center', va='bottom',
                        fontsize=13, color='#111111', zorder=6)

        ax.set_ylim(len(methods) - .5, -.65)
        ax.set_xlim(.05 if suffix == 'topk' else .055, .08)
        ax.set_xticks([.05, .06, .07, .08] if suffix == 'topk'
                      else [.055, .06, .065, .07, .075, .08])
        ax.tick_params(axis='x', labelsize=12)
        ax.set_yticks(np.arange(len(methods)), labels)
        ax.set_xlabel('Mean test RankIC')
        ax.axvline(authors_checkpoint_rankic, color='#0072B2', linewidth=1.0,
                   linestyle=(0, (1.5, 1.5)), zorder=3)
        ax.text(authors_checkpoint_rankic, 1.02, "Authors' checkpoint: 0.0691",
                transform=ax.get_xaxis_transform(), ha='right', va='bottom',
                fontsize=16, color='#0072B2',
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2.5},
                zorder=6)
        ax.grid(axis='x', color='#DEDEDE', linewidth=.55)
        ax.grid(axis='y', visible=False)
        ax.set_axisbelow(True)
        for side in ['top', 'right', 'left']:
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#292D32')
        ax.tick_params(axis='y', length=0, pad=11)
        fig.subplots_adjust(left=.49 if suffix == 'ranking' else (.43 if len(methods) > 2 else .48),
                            right=.97, bottom=.21, top=.87)
        fig.text(.72, .055, 'Whiskers: sample SD across seeds',
                 ha='center', fontsize=11, color='#444444')
        fig.savefig(HERE / f'comparison_rankic_{suffix}.png', dpi=250)
        fig.savefig(HERE / f'comparison_rankic_{suffix}.svg')
        plt.close(fig)


if __name__ == '__main__':
    main()
