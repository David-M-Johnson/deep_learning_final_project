"""Summarize completed editing experiments with paired date-block uncertainty."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(path):
    raw=json.loads((path/'results.json').read_text())
    rows=pd.DataFrame([{'seed':r['seed'],'method':r['method'],**r['test']} for r in raw['results']])
    result={'source':str(path),'smoke':raw['protocol'].get('smoke',False),
            'finalists':raw['finalists'],'checks':raw['checks'],
            'per_seed':rows.to_dict('records'),'groups':{}}
    for scope,seeds in [('all_seeds',[0,1,2,3,4]),('transfer_seeds',[3,4])]:
        result['groups'][scope]={}
        for method in rows.method.unique():
            selected=rows[(rows.method==method)&rows.seed.isin(seeds)]
            summary={'seeds':selected.seed.tolist()}
            for metric in ['IC','RankIC','ICIR','RankICIR']:
                summary[metric]={'mean':float(selected[metric].mean()),'sample_std':float(selected[metric].std(ddof=1))}
            deltas=[]
            for seed in selected.seed:
                a=pd.read_csv(path/f'seed{seed}/original_daily.csv')
                b=pd.read_csv(path/f'seed{seed}/{method}_daily.csv')
                assert a.date.equals(b.date)
                deltas.append(b.RankIC.to_numpy()-a.RankIC.to_numpy())
            matrix=np.array(deltas);daily=matrix.mean(0)
            rng=np.random.default_rng(0);n=len(daily);means=[]
            for _ in range(5000):
                starts=rng.integers(n,size=int(np.ceil(n/20)));ix=((starts[:,None]+np.arange(20))%n).ravel()[:n]
                means.append(daily[ix].mean())
            summary['paired_RankIC']={'mean_delta':float(daily.mean()),
                  'positive_seeds':int((matrix.mean(1)>0).sum()),
                  'date_block_ci95':np.quantile(means,[.025,.975]).tolist(),
                  'seed_deltas':matrix.mean(1).tolist()}
            result['groups'][scope][method]=summary
    result['uncertainty_note']='20-date circular moving-block bootstrap, 5000 draws, seed0; dates shared across seeds and resampled together. Conditional on checkpoint/edit selection; no multiple-search correction or new-period generalization guarantee.'
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=summarize(a.run)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    for scope,methods in result['groups'].items():
        print(scope)
        for method,r in methods.items():
            print(method, 'RankIC',round(r['RankIC']['mean'],6),'delta',round(r['paired_RankIC']['mean_delta'],6),'CI',r['paired_RankIC']['date_block_ci95'])


if __name__=='__main__':main()
