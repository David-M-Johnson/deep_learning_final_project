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
import numpy as np
import pandas as pd

METRICS = ['IC', 'RankIC', 'ICIR', 'RankICIR']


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
        assert row['width']==256
        rows.append({'method':f"Top-{int(row['k'])}",'seed':int(row['seed']),**{m:row[m] for m in METRICS}})
    for campaign, prefix, label in [('five_seed_controls','ranking_seed','Ranking loss'),('temporal_recency_seeds','temporal_seed','Temporal recency')]:
        for path in sorted((ROOT/'runs'/campaign).glob(prefix+'*/results.json')):
            result=json.loads(path.read_text())
            if result.get('smoke_only') or 'test' not in result: continue
            config_path=path.with_name('manifest.json')
            config=json.loads(config_path.read_text())['config']
            assert config['width']==256
            source(path); source(config_path)
            rows.append({'method':label,'seed':int(config['seed']),**{m:result['test'][m] for m in METRICS}})
    snapshot={'captured_at':datetime.now().astimezone().isoformat(),'source_sha256':sources,
              'notes':'CSI300 test, 611 dates, width 256. Completed runs only. Ranking seed 0 uses new campaign, not historical duplicate. Dense reproduction uses a different training runner; Dense control is the extensions matched historical seed-0 MSE control. Unequal seed counts; exploratory test results, no significance claim. IR metrics are not annualized.'}
    pd.DataFrame(rows).to_csv(HERE/'completed_metrics.csv',index=False)
    (HERE/'sources.json').write_text(json.dumps(snapshot,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true',help='Refresh snapshot from completed local results')
    args=parser.parse_args()
    if args.refresh: collect()
    frame=pd.read_csv(HERE/'completed_metrics.csv')
    order=['Dense reproduction','Top-10','Top-50','Top-100','Ranking loss','Temporal recency']
    colors=['#777777','#56B4E9','#0072B2','#174A7E','#D55E00','#009E73']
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
    fig,axes=plt.subplots(2,2,figsize=(13,8.8))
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
    print(pd.DataFrame(summary)[['method','n_seeds']+[m+'_mean' for m in METRICS]].to_string(index=False))


if __name__=='__main__': main()
