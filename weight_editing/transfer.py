"""Select a shared direct-edit rule on three seeds; transfer to seeds 3 and 4."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

from explore import ROOT, DailyData, apply, bootstrap, cache, candidates, checksum, diagnostics, dump, load_model, score


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous',type=Path,default=ROOT/'runs/direct_weight_edits_v2')
    parser.add_argument('--joint-grid',action='store_true',help='Joint temporal QK/stock-PC grid, re-evaluated on all discovery seeds')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(0)
    recipes=candidates()
    if args.joint_grid:
        recipes=[]
        for factor in [.4,.5,.65,.8,.9,1.]:
            for alpha in [0.,.15,.3,.6,.9]:
                edits=[{'kind':'qk','layer':2,'head':-1,'factor':factor},
                       {'kind':'project','label':'stock','mode':'pc','alpha':alpha}]
                recipes.append({'name':f'joint_{factor}_{alpha}','family':'joint','kind':'combine','edits':edits})
        controls=[]
        for i,r in enumerate(recipes):
            edits=[dict(e) for e in r['edits']]
            edits[1].update(random=True,random_seed=2000+i)
            controls.append({'name':f'joint_random_{i}','family':'random','kind':'combine','edits':edits})
        recipes+=controls
    protocol={'discovery_seeds':[0,1,2],'transfer_seeds':[3,4],
              'selection':'maximize mean first-half validation RankIC delta, subject to nonnegative delta in every discovery seed; original wins ties',
              'confirmation':'remaining 27 dates, reported only; never used for selection',
              'candidates':recipes,'gradients':False,'joint_grid':args.joint_grid,
              'limitations':['Test period previously inspected; all findings exploratory.',
                            'Discovery checkpoints all trained on the same training dates.',
                            'Validation upstream processing caveat persists.',
                            'Seed transfer is not a new date holdout.',
                            'No claim that model-authored proposals outperform conventional search.']}
    if args.joint_grid:
        protocol['selection']='maximize mean delta over both validation halves and discovery seeds, requiring nonnegative gain in all six seed/half cells; original wins ties'
        protocol['confirmation']='Both halves used for joint-grid selection; no untouched validation confirmation remains.'
    dump(out/'protocol.json',protocol)
    shutil.copy2(__file__,out/'transfer.py');shutil.copy2(Path(__file__).with_name('explore.py'),out/'explore.py')
    dump(out/'status.json',{'state':'waiting_for_first_exploration'})
    while not (args.previous/'results.json').exists():
        time.sleep(15)
    prev=json.loads((args.previous/'results.json').read_text())
    data_dir=ROOT/'milestone_work/data/opensource'
    train=DailyData(data_dir/'csi300_dl_train.pkl','2008-01-01','2020-03-31',purge=5)
    train.groups=train.groups[-60:];training=cache(train);del train;gc.collect()
    valid=DailyData(data_dir/'csi300_dl_valid.pkl','2020-04-01','2020-06-30',purge=5)
    validation=cache(valid);valid_manifest=valid.manifest;del valid;gc.collect()
    searches={} if args.joint_grid else {2:json.loads((args.previous/'search.json').read_text())}
    identity={'name':'original','family':'original','kind':'identity'}
    for seed in ([0,1,2] if args.joint_grid else [0,1]):
        model,cp,source=load_model(seed);diag=diagnostics(model,training)
        torch.save(diag,out/f'diagnostics_seed{seed}.pt')
        rows=[]
        for i,recipe in enumerate([identity]+recipes):
            model.load_state_dict(apply(cp['model_state_dict'],recipe,diag),strict=True)
            metrics,daily=score(model,validation)
            rows.append({'recipe':recipe,'search_RankIC':float(np.mean([r['RankIC'] for r in daily[:27]])),
                         'confirmation_RankIC':float(np.mean([r['RankIC'] for r in daily[27:]])), 'validation':metrics})
            dump(out/f'search_seed{seed}.json',rows)
            dump(out/'status.json',{'state':'search','seed':seed,'evaluated':i+1,'total':len(recipes)+1})
            if i%20==0:print('POOLED SEARCH',seed,i+1,flush=True)
        searches[seed]=rows
    pooled=[]
    for i,recipe in enumerate([identity]+recipes):
        deltas=[searches[s][i]['search_RankIC']-searches[s][0]['search_RankIC'] for s in [0,1,2]]
        confirms=[searches[s][i]['confirmation_RankIC']-searches[s][0]['confirmation_RankIC'] for s in [0,1,2]]
        pooled.append({'recipe':recipe,'search_deltas':deltas,'confirmation_deltas':confirms,
                       'mean_search_delta':float(np.mean(deltas)),
                       'mean_validation_delta':float(np.mean(deltas+confirms)),
                       'eligible':min(deltas+confirms)>=0 if args.joint_grid else min(deltas)>=0})
    dump(out/'pooled_search.json',pooled)
    finalists={'original':pooled[0]}
    for family in (['joint','random'] if args.joint_grid else ['attention','direction','gate_neuron','random']):
        pool=[r for r in pooled if r['eligible'] and r['recipe']['family'] in [family,'original']]
        finalists[family]=max(pool,key=lambda r:r['mean_validation_delta'] if args.joint_grid else r['mean_search_delta'])
    if not args.joint_grid:
        combined={'name':'pooled_combined','family':'combined','kind':'combine',
                  'edits':[finalists[f]['recipe'] for f in ['attention','direction','gate_neuron'] if finalists[f]['recipe']['kind']!='identity']}
        finalists['combined']={'recipe':combined}
    # Fixed previously explored broad-scaling reference, not a newly tuned candidate.
    finalists['pilot_qk_0.8']={'recipe':{'name':'pilot_qk_0.8','family':'reference','kind':'qk','layer':2,'head':-1,'factor':.8}}
    dump(out/'finalists.json',finalists)
    print('POOLED FINALISTS',json.dumps(finalists),flush=True)
    test=DailyData(data_dir/'csi300_dl_test.pkl','2020-07-01','2022-12-31')
    test_manifest=test.manifest;testing=cache(test);del test;gc.collect()
    results=[];checks=[]
    for seed in [3,4,0,1,2]:
        model,cp,source=load_model(seed);before=checksum(source)
        diag=diagnostics(model,training)
        torch.save(diag,out/f'diagnostics_seed{seed}.pt')
        sd=out/f'seed{seed}';sd.mkdir()
        for name,row in finalists.items():
            state=apply(cp['model_state_dict'],row['recipe'],diag)
            path=sd/f'{name}.pt'
            torch.save({'model_state_dict':state,'config':cp['config'],'source_sha256':before,
                        'edit':row['recipe'],'inference_only':True},path)
            restored=torch.load(path,map_location='cpu',weights_only=False)
            assert all(torch.equal(v,restored['model_state_dict'][k]) for k,v in state.items())
            model.load_state_dict(restored['model_state_dict'],strict=True)
            dump(out/'status.json',{'state':'test','seed':seed,'finalist':name})
            metrics,daily=score(model,testing)
            pd.DataFrame(daily).to_csv(sd/f'{name}_daily.csv',index=False)
            if name=='original':baseline=daily
            record={'seed':seed,'method':name,'test':metrics,'paired':bootstrap(baseline,daily)}
            results.append(record);dump(out/'test_results.json',results)
            print('POOLED TEST',json.dumps(record),flush=True)
        assert checksum(source)==before
        checks.append({'seed':seed,'source_sha256':before,'source_unchanged':True,'reload_equal':True})
    dump(out/'results.json',{'protocol':protocol,'finalists':finalists,'validation_manifest':valid_manifest,
                            'test_manifest':test_manifest,'results':results,'checks':checks})
    dump(out/'status.json',{'state':'complete'})


if __name__=='__main__':main()
