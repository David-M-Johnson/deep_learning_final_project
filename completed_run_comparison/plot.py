"""Snapshot completed width-256 test results and plot seed means/observations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE/'.cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

METRICS = ['IC', 'RankIC', 'ICIR', 'RankICIR']

# Use the grouped seeds 0–2 campaign plus the completed seed 3 run.
# Exclude standalone seed 1/2 reruns and incomplete seed 4 attempts.
RANKING_05_RUNS = [
    'ranking loss/runs/rank05_seeds01/seed0',
    'ranking loss/runs/rank05_seeds01/seed1',
    'ranking loss/runs/rank05_seeds01/seed2',
    'ranking loss/runs/pairwise_weight_0_5_seeds3_4/seed3',
]

RANKING_10_RUNS = [
    f'ranking loss/runs/pairwise_weight_1_seeds1_2/seed{seed}' for seed in [1, 2]
] + [
    f'ranking loss/runs/pairwise_weight_1_seeds3_7/seed{seed}' for seed in range(3, 8)
]


def collect():
    rows, sources = [], {}
    def source(path):
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    path=ROOT/'milestone_work/verified_reproduction/outputs/public_release_test/comparison.csv'
    source(path)
    for row in pd.read_csv(path).to_dict('records'):
        if row['model'].startswith('ours_threshold'):
            rows.append({'method':'Dense reproduction','seed':int(row['seed']), **{m:row[m] for m in METRICS}})
    path=ROOT/'ranking loss/results.csv'; source(path)
    for row in pd.read_csv(path).to_dict('records'):
        if row['model']=='dense_mse':
            rows.append({'method':'Dense control','seed':0, **{m:row['test_'+m] for m in METRICS}})
    path=ROOT/'top k/results.csv'; source(path)
    for row in pd.read_csv(path).to_dict('records'):
        if row['mode'] != 'topk':
            continue
        assert row['width']==256
        rows.append({'method':f"Top-{int(row['k'])}",'seed':int(row['seed']),**{m:row[m] for m in METRICS}})
    for campaign, prefix, label in [('five_seed_controls','ranking_seed','Ranking loss (0.1)'),('temporal_recency_seeds','temporal_seed','Temporal recency')]:
        for path in sorted((ROOT/'runs'/campaign).glob(prefix+'*/results.json')):
            result=json.loads(path.read_text())
            if result.get('smoke_only') or 'test' not in result: continue
            config_path=path.with_name('manifest.json')
            config=json.loads(config_path.read_text())['config']
            assert config['width']==256
            source(path); source(config_path)
            rows.append({'method':label,'seed':int(config['seed']),**{m:result['test'][m] for m in METRICS}})
    reference = json.loads((ROOT/'runs/five_seed_controls/ranking_seed0/manifest.json').read_text())
    reference_test = json.loads((ROOT/'runs/five_seed_controls/ranking_seed0/results.json').read_text())['test_manifest']
    for weight, directory in ([(0.5, d) for d in RANKING_05_RUNS]
                              + [(1.0, d) for d in RANKING_10_RUNS]):
        path = ROOT/directory/'results.json'
        config_path = path.with_name('manifest.json')
        result = json.loads(path.read_text())
        manifest = json.loads(config_path.read_text())
        config = manifest['config']
        assert config['ranking_weight'] == weight and config['width'] == 256
        assert config['limit_dates'] is None and not result.get('smoke_only')
        for split in ['train', 'validation']:
            assert manifest[split]['sha256'] == reference[split]['sha256']
        for key in ['sha256', 'dates', 'selected_start', 'selected_end']:
            assert result['test_manifest'][key] == reference_test[key]
        source(path); source(config_path)
        rows.append({'method':f'Ranking loss ({weight:.1f})', 'seed':int(config['seed']),
                     **{m:result['test'][m] for m in METRICS}})
    assert len({(r['method'], r['seed']) for r in rows}) == len(rows), 'Duplicate method/seed'
    snapshot={'captured_at':datetime.now().astimezone().isoformat(),'source_sha256':sources,
              'ranking_10_run_selection': {'included': RANKING_10_RUNS, 'rule': 'All seven completed seeds 1–7; no completed seed 0 available.'},
              'ranking_05_run_selection': {'included': RANKING_05_RUNS, 'rule': 'Grouped seeds 0–2 campaign plus completed seed 3; standalone seed 1/2 reruns excluded without comparing scores; seed 4 attempts lack completed test results.'},
              'notes':'CSI300 test, 611 dates, width 256. Completed runs only. Ranking 0.1 seed 0 uses new campaign, not historical duplicate. Ranking 1.0 uses seven completed seeds (1–7), with no seed 0. Ranking 0.5 uses four unique completed seeds (0–3); see explicit source selection. Dense reproduction uses a different training runner; Dense control is the extensions matched historical seed-0 MSE control. Unequal seed counts; exploratory test results, no significance claim. IR metrics are not annualized.'}
    pd.DataFrame(rows).to_csv(HERE/'completed_metrics.csv',index=False)
    (HERE/'sources.json').write_text(json.dumps(snapshot,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true',help='Refresh snapshot from completed local results')
    args=parser.parse_args()
    if args.refresh: collect()
    frame=pd.read_csv(HERE/'completed_metrics.csv')
    order=['Dense reproduction','Top-10','Top-50','Top-100','Top-150','Ranking loss (0.1)','Ranking loss (0.5)','Ranking loss (1.0)','Temporal recency']
    colors=['#777777','#56B4E9','#0072B2','#174A7E','#6F4E7C','#D55E00','#E69F00','#A65E00','#009E73']
    summary=[]
    for method in order:
        group=frame[frame.method==method]
        row={'method':method,'n_seeds':len(group)}
        for metric in METRICS:
            row[metric+'_mean']=group[metric].mean()
            row[metric+'_population_std']=group[metric].std(ddof=0)
        summary.append(row)
    pd.DataFrame(summary).to_csv(HERE/'averages.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(15,8.8))
    for ax,metric in zip(axes.flat,METRICS):
        for i,(method,color) in enumerate(zip(order,colors)):
            vals=frame.loc[frame.method==method,metric].to_numpy()
            ax.bar(i,vals.mean(),color=color,alpha=.72,width=.67,zorder=2)
            offsets=np.linspace(-.13,.13,len(vals)) if len(vals)>1 else [0]
            ax.scatter(i+np.array(offsets),vals,s=35,facecolors='white',edgecolors='#202020',linewidths=1,zorder=4)
            ax.plot([i-.23,i+.23],[vals.mean()]*2,color='#202020',lw=2,zorder=5)
            ax.annotate(f'{vals.mean():.4f}',(i,max(vals)),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
        ax.set_title(metric+' (higher is better)',loc='left',weight='bold')
        ax.set_xticks(range(len(order)),[m.replace(' ','\n')+f'\nn={sum(frame.method==m)}' for m in order],fontsize=9)
        ax.set_ylim(0,frame[metric].max()*1.2)
        ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    captured=json.loads((HERE/'sources.json').read_text())['captured_at']
    fig.suptitle('Completed width-256 MASTER experiments · CSI300 test',fontsize=17,weight='bold',y=.98)
    fig.text(.5,.925,'Bars / black marks = seed means    •    White circles = individual seeds    •    n = completed seeds',ha='center',fontsize=11)
    fig.text(.06,.025,'Snapshot: '+captured[:16].replace('T',' ')+' Eastern. Unequal seed counts; single-seed top-k results are preliminary.\nDense reproduction and extension runs use separate training runners. Test period: Jul 2020–Dec 2022; no significance claim.',fontsize=9,color='#444444')
    fig.subplots_adjust(top=.86,bottom=.16,hspace=.58,wspace=.19)
    fig.savefig(HERE/'comparison.png',dpi=200,bbox_inches='tight')
    fig.savefig(HERE/'comparison.svg',bbox_inches='tight')
    plt.close(fig)

    # Paper-column version focused on RankIC. Multi-seed bars show sample SD;
    # single-seed variants have no SD estimate and therefore no error bar.
    cm=Path(matplotlib.get_data_path())/'fonts/ttf/cmr10.ttf'
    if not cm.exists():
        raise FileNotFoundError('Computer Modern cmr10.ttf unavailable')
    font_manager.fontManager.addfont(str(cm))
    family=font_manager.FontProperties(fname=str(cm)).get_name()
    plt.rcParams.update({'font.family':family,'font.size':11,
        'mathtext.fontset':'cm','axes.formatter.use_mathtext':True,
        'axes.unicode_minus':False,'axes.labelsize':12,'xtick.labelsize':10.5,
        'ytick.labelsize':10.5,'legend.fontsize':10.5,
        'figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white','text.color':'#292D32',
        'axes.labelcolor':'#292D32','xtick.color':'#292D32',
        'ytick.color':'#292D32'})
    metric='RankIC'
    rankic_order=sorted(
        (method for method in order if method not in {'Top-10', 'Top-50'}),
        key=lambda method:frame.loc[frame.method==method,metric].mean(),
        reverse=True)
    family_colors = {
        'Dense reproduction': '#777777', 'Temporal recency': '#009E73',
        'Ranking loss (0.1)': '#D55E00', 'Ranking loss (0.5)': '#D55E00', 'Ranking loss (1.0)': '#D55E00',
        'Top-100': '#174A7E', 'Top-150': '#174A7E',
    }
    # Two-column paper figure; shared row coordinates keep text and marks aligned.
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
    rankic_fig = plt.figure(figsize=(7.1, 2.75))
    text_ax = rankic_fig.add_axes([.025, .23, .565, .60])
    ax = rankic_fig.add_axes([.635, .23, .335, .60], sharey=text_ax)
    text_ax.set_xlim(0, 1)
    text_ax.set_ylim(len(rankic_order)-.5, -.5)
    text_ax.axis('off')
    for x, heading, align in [(0, 'Method', 'left'), (.53, 'Seeds', 'center'),
                               (.82, r'Mean $\pm$ SD', 'center')]:
        text_ax.text(x, 1.08, heading, transform=text_ax.transAxes,
                     ha=align, va='bottom', fontsize=10)
    for i, method in enumerate(rankic_order):
        vals = frame.loc[frame.method == method, metric].to_numpy(dtype=float)
        mean = float(vals.mean())
        n = len(vals)
        sample_sd = float(vals.std(ddof=1)) if n > 1 else None
        color = family_colors[method]
        text_ax.text(0, i, method, ha='left', va='center', fontsize=10)
        text_ax.text(.53, i, str(n), ha='center', va='center', fontsize=10)
        value = (f'{mean:.4f} $\pm$ {sample_sd:.4f}' if sample_sd is not None
                 else f'{mean:.4f} (NA)')
        text_ax.text(.82, i, value, ha='center', va='center', fontsize=10)
        ax.plot(mean, i, 'o', color=color, markersize=5, zorder=5)
        if sample_sd is not None:
            ax.errorbar(mean, i, xerr=sample_sd, fmt='none', ecolor=color,
                        capsize=2.5, lw=1.2, zorder=4)
    ax.set_xlim(.055, .08)
    ax.set_xticks([.06, .07, .08])
    ax.tick_params(axis='x', labelsize=10)
    ax.set_yticks([])
    ax.set_xlabel('Mean test RankIC', fontsize=10, labelpad=5)
    ax.grid(axis='x', color='#E5E5E5', linewidth=.55)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(.8)
    # Crop all formats to the same artist bounds with a small print-safe margin.
    for extension in ['png', 'svg', 'pdf']:
        rankic_fig.savefig(HERE/f'comparison_rankic.{extension}', dpi=600,
                           bbox_inches='tight', pad_inches=.08, facecolor='white')
    plt.close(rankic_fig)

    # Compact LaTeX-style table accompanying the RankIC-only figure.
    table_rows=[]
    latex_rows=[]
    for method in rankic_order:
        vals=frame.loc[frame.method==method,metric].to_numpy(dtype=float)
        mean=float(vals.mean())
        if len(vals)>1:
            uncertainty=float(vals.std(ddof=1))
            display=f'{mean:.4f} $\\pm$ {uncertainty:.4f}'
            latex_value=f'${mean:.4f} \\pm {uncertainty:.4f}$'
        else:
            display=f'{mean:.4f} (NA)'
            latex_value=f'${mean:.4f} \\pm \\mathrm{{NA}}$'
        n=len(vals)
        table_rows.append([method,str(n),display])
        latex_rows.append(f'{method} & {n} & {latex_value} \\\\')

    table_fig,table_ax=plt.subplots(figsize=(4.5,2.7))
    table_ax.axis('off')
    table=table_ax.table(cellText=table_rows,
        colLabels=['Method',r'$n$',r'Mean RankIC $\pm$ SD'],
        colWidths=[.46,.10,.44],cellLoc='center',loc='center',
        bbox=[0,.19,1,.79])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row,col),cell in table.get_celld().items():
        cell.set_facecolor('white')
        cell.set_edgecolor('#414141')
        cell.set_linewidth(.45)
        cell.visible_edges='B'
        if row==0:
            cell.visible_edges='TB'
            cell.set_linewidth(.8)
        if col==0 and row>0:
            cell.get_text().set_ha('left')
    table_fig.text(.5,.075,'Sample SD across seeds; NA = not estimable for n=1.',
                   ha='center',fontsize=8.5,color='#444444')
    table_fig.savefig(HERE/'comparison_rankic_table.png',dpi=250,
                      facecolor='white')
    plt.close(table_fig)

    latex=('\\begin{tabular}{lrc}\n'
           '\\toprule\n'
           'Method & $n$ & Mean RankIC $\\pm$ SD \\\\\n'
           '\\midrule\n'
           +'\n'.join(latex_rows)+'\n'
           '\\bottomrule\n'
           '\\end{tabular}\n'
           '\\par\\smallskip{\\footnotesize Sample SD across seeds; '
           'NA = not estimable for $n=1$.}\n')
    (HERE/'comparison_rankic_table.tex').write_text(latex)
    # Numeric export uses sample SD, matching the figure error bars.
    # Blank uncertainties for n=1 distinguish unavailable estimates from zero.
    uncertainty_rows = []
    all_metric_latex_rows = []
    for method in order:
        group = frame[frame.method == method]
        n = len(group)
        cells = []
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if n > 1 else float('nan')
            sem = sd / np.sqrt(n) if n > 1 else float('nan')
            uncertainty_rows.append({
                'method': method, 'metric': metric, 'n_seeds': n,
                'seeds': ','.join(str(int(seed)) for seed in sorted(group.seed)),
                'mean': mean, 'sample_sd': sd, 'sem': sem,
            })
            cells.append(f'${mean:.4f} \\pm {sd:.4f}$' if n > 1
                         else f'${mean:.4f} \\pm \\mathrm{{NA}}$')
        all_metric_latex_rows.append(' & '.join([method, str(n), *cells]) + r' \\')
    pd.DataFrame(uncertainty_rows).to_csv(HERE/'summary_uncertainty.csv', index=False)
    all_metric_latex = (
        r'\begin{tabular}{lrcccc}' + '\n' + r'\toprule' + '\n'
        + r'Method & $n$ & IC & RankIC & ICIR & RankICIR \\' + '\n'
        + r'\midrule' + '\n' + '\n'.join(all_metric_latex_rows) + '\n'
        + r'\bottomrule' + '\n' + r'\end{tabular}' + '\n'
        + r'\par\smallskip{\footnotesize Mean $\pm$ sample SD across seeds; '
          r'NA = not estimable for $n=1$. ICIR and RankICIR are not annualized.}' + '\n')
    (HERE/'comparison_all_metrics_table.tex').write_text(all_metric_latex)
    print(pd.DataFrame(summary)[['method','n_seeds']+[m+'_mean' for m in METRICS]].to_string(index=False))


if __name__=='__main__': main()
