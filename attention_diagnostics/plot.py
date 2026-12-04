"""Rebuild paper figures from compact attention diagnostics and sector snapshots."""
import json
import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def setup():
    font = Path(matplotlib.get_data_path())/'fonts/ttf/cmr10.ttf'
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size': 10, 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
        'axes.unicode_minus': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'axes.linewidth': .7, 'savefig.facecolor': 'white'})


def save(fig, stem):
    for extension in ['png', 'svg', 'pdf']:
        fig.savefig(HERE/'output'/f'{stem}.{extension}', dpi=600,
                    bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def plot_concentration():
    frame = pd.read_csv(HERE/'output/seed_concentration.csv')
    grouped = frame.groupby('k')
    result = grouped.agg(mean_mass=('mass','mean'), sample_sd=('mass','std'),
                         n_seeds=('seed','size'), nonself_mean=('nonself_mass','mean'),
                         nonself_sample_sd=('nonself_mass','std')).reset_index()
    result.to_csv(HERE/'output/concentration_summary.csv', index=False)
    k = np.r_[0, result.k.to_numpy()]
    mean = np.r_[0, result.mean_mass.to_numpy()]
    sd = np.r_[0, result.sample_sd.to_numpy()]
    fig, ax = plt.subplots(figsize=(4.8, 2.9), layout='constrained')
    ax.fill_between(k, np.clip(mean-sd,0,1), np.clip(mean+sd,0,1),
                    color='#174A7E', alpha=.15, linewidth=0)
    ax.plot(k, mean, color='#174A7E', lw=1.6, label='Dense MASTER')
    ax.plot(k, k/300, color='#777777', lw=1, ls='--', label='Uniform attention')
    for number, position in [(50, (18, .69)), (100, (140, .32))]:
        value = result.set_index('k').loc[number, 'mean_mass']
        ax.plot([number,number], [0,value], color='#174A7E', lw=.7, ls=':')
        ax.plot(number, value, 'o', color='#174A7E', ms=4)
        ax.annotate(f'Top {number}: {value:.1%}', (number,value),
                    xytext=position, textcoords='data', fontsize=9,
                    ha='left', va='bottom',
                    arrowprops={'arrowstyle':'-', 'color':'#555555', 'lw':.6},
                    bbox={'facecolor':'white', 'edgecolor':'none', 'pad':1.5})
    ax.set(xlim=(0,300), ylim=(0,1.02), xlabel='Number of highest-weight neighbors, $k$',
           ylabel='Cumulative attention mass')
    ax.set_xticks([0,50,100,150,200,250,300])
    ax.set_yticks([0,.25,.5,.75,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis='y', color='#E5E5E5', lw=.5)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    save(fig, 'attention_concentration')
    return result


def plot_sectors():
    data = np.load(HERE/'output/neighbor_counts.npz')
    mapping = pd.read_csv(HERE/'stock_industries.csv', dtype={'industry': str}).fillna('')
    taxonomy = pd.read_csv(HERE/'industry_sectors.csv', dtype={'industry': str}).set_index('industry').sector.to_dict()
    mapping['sector'] = mapping.industry.map(taxonomy).fillna('Unclassified')
    mapping.to_csv(HERE/'output/stock_sector_mapping.csv', index=False)
    labels = mapping.set_index('instrument').sector.reindex(data['stocks']).fillna('Unclassified')
    sectors = sorted(set(labels)-{'Unclassified'})
    observed, expected = [], []
    rows = []
    for source in sectors:
        obs_row, exp_row = [], []
        for target in sectors:
            sel = np.ix_(np.flatnonzero(labels==source), np.flatnonzero(labels==target))
            obs = float(data['observed'][sel].sum())
            exp = float(data['expected'][sel].sum())
            obs_row.append(obs); exp_row.append(exp)
            rows.append({'query_sector': source, 'neighbor_sector': target,
                         'observed_edges': obs, 'expected_random_edges': exp,
                         'enrichment': obs/exp if exp else np.nan})
        observed.append(obs_row); expected.append(exp_row)
    pd.DataFrame(rows).to_csv(HERE/'output/sector_enrichment.csv', index=False)
    observed, expected = np.array(observed), np.array(expected)
    ratios = np.divide(observed, expected, out=np.full_like(observed, np.nan), where=expected>0)
    logs = np.log2(ratios)
    vmax = max(.5, float(np.nanmax(np.abs(logs))))
    fig, ax = plt.subplots(figsize=(6.7, 5.5), layout='constrained')
    im = ax.imshow(logs, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    for i in range(len(sectors)):
        for j in range(len(sectors)):
            ax.text(j,i,f'{ratios[i,j]:.2f}',ha='center',va='center',fontsize=7,
                    color='white' if abs(logs[i,j]) > .65*vmax else '#222222')
    ax.set_xticks(range(len(sectors)), sectors, rotation=45, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(len(sectors)), sectors)
    ax.tick_params(length=0, labelsize=9)
    ax.set_title('Top-100 neighbors of dense MASTER\nCSRC 2021 Q3 snapshot; retrospective grouping',
                 fontsize=10, pad=12)
    ax.set_xlabel('Neighbor stock sector', labelpad=8)
    ax.set_ylabel('Query stock sector', labelpad=8)
    cbar = fig.colorbar(im, ax=ax, shrink=.77, pad=.035)
    cbar.set_ticks(np.log2([2/3, .8, 1, 1.25, 1.5]))
    cbar.set_ticklabels(['0.67', '0.80', '1.00', '1.25', '1.50'])
    cbar.set_label('Observed / expected edges (log scale)', fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    valid = np.array(labels!='Unclassified')
    sel = np.ix_(np.flatnonzero(valid), np.flatnonzero(valid))
    summary = {'classified_stocks': int(valid.sum()), 'total_stocks': len(valid),
               'classified_observed_edge_fraction': float(data['observed'][sel].sum()/data['observed'].sum()),
               'same_sector_enrichment': float(np.trace(observed)/np.trace(expected)),
               'sector_scheme': 'Explicit project grouping of CSRC two-digit industries; not GICS',
               'classification': 'Official CSRC 2021-Q3 snapshot applied retrospectively; not date-by-date historical labels',
               'cell_labels': 'Observed / expected directed edge counts; random baseline respects date-specific universe and excludes self'}
    (HERE/'output/sector_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    save(fig, 'top100_sector_structure')
    # Retain the original export and rebuild the separately styled paper version.
    (HERE/'output/top100_vs_random100.png').write_bytes(
        (HERE/'output/top100_sector_structure.png').read_bytes())
    ax.set_title('')
    ax.set_xlabel('Key stock sector', fontsize=15, labelpad=8)
    ax.set_ylabel('Query stock sector', fontsize=15, labelpad=8)
    cbar.set_label('Observed / expected edges', fontsize=15, labelpad=14)
    fig.savefig(HERE/'output/top100_vs_random100_no_title.png', dpi=600,
                bbox_inches='tight')
    return summary


def main():
    setup()
    meta = json.loads((HERE/'output/provenance.json').read_text())
    assert not meta['partial'], 'Use full extraction for paper figures'
    assert meta['test']['dates']==611
    assert meta['test']['stocks_min']==meta['test']['stocks_max']==300
    result = plot_concentration()
    sectors = plot_sectors()
    highlights = result[result.k.isin([50,100])]
    captions = (
        'Figure 1. Attention concentration in dense MASTER. Cumulative row-softmax '
        'attention mass is computed before dropout, separately for each query stock, '
        'head and input timestep, then averaged over 611 CSI300 test dates '
        '(2020-07-01 to 2022-12-30) and three fixed width-256 baseline seeds (0-2). '
        'Shading is sample SD across seed-level mean curves, not a confidence interval. '
        'Self is eligible within k. Dashed line is uniform attention over 300 stocks. '
        + ' '.join(f"Top {int(r.k)}: {r.mean_mass:.2%} +/- {r.sample_sd:.2%} (sample SD)."
                   for r in highlights.itertuples())
        + f" Mean self-attention mass is {pd.read_csv(HERE/'output/seed_concentration.csv').groupby('seed').self_mass.first().mean():.2%}. "
        'Conditional non-self curves and per-seed values are supplied in the data exports.\n\n'
        'Figure 2. Sector structure of the dense baseline\'s top-100 non-self attention neighbors. '
        'Rows are query sectors and columns are neighbor sectors. Cell labels show '
        'observed directed binary edge counts divided by expected counts under '
        'uniform selection of 100 of the other 299 stocks, within each date; '
        'the color encodes log2 of that ratio (0 = no enrichment). Counts average '
        'over two heads/eight timesteps and sum over stocks, dates and three seeds. '
        'This is the top-100 graph extracted from dense MASTER, not the separately '
        'trained sparse model. Sector-size and date-specific universe exposure are '
        'accounted for in the denominator. Official CSRC 2021-Q3 industry labels '
        '(published 2021-11-10) are grouped using the explicit project taxonomy, '
        'not GICS. The fixed snapshot is applied retrospectively, not as '
        'date-by-date historical classifications. '
        f"Coverage: {sectors['classified_stocks']}/{sectors['total_stocks']} stocks; "
        f"{sectors['classified_observed_edge_fraction']:.1%} of selected edges have both endpoints classified. "
        'Unclassified endpoints are excluded from both observed and expected sector counts. '
        'No significance or forecasting benefit is inferred from sector alignment.\n')
    (HERE/'output/captions.txt').write_text(captions)
    inputs = ['extract.py', 'plot.py', 'fetch_sectors.py', 'stock_industries.csv',
              'industry_sectors.csv', 'sector_sources.json', 'output/provenance.json',
              'output/seed_concentration.csv', 'output/neighbor_counts.npz']
    hashes = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in inputs}
    (HERE/'output/figure_sources.json').write_text(json.dumps({
        'input_sha256': hashes, 'matplotlib': matplotlib.__version__}, indent=2)+'\n')
    print(highlights.to_string(index=False))
    print(json.dumps(sectors, indent=2))


if __name__ == '__main__': main()
