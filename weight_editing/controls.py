"""Isolate neuron and random-direction controls from the frozen v2 search."""
import argparse
import gc
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

from explore import ROOT, DailyData, apply, bootstrap, cache, checksum, dump, load_model, score


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--norm-matched-direction',action='store_true');args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(0)
    previous=ROOT/'runs/direct_weight_edits_v2'
    search=json.loads((previous/'search.json').read_text())
    finalists={}
    for name,family,kind in [('random_direction','random','project'),
                             ('neurons','gate_neuron','neurons'),('random_neurons','random','neurons')]:
        pool=[search[0]]+[r for r in search if r['recipe']['family']==family and r['recipe']['kind']==kind]
        finalists[name]=max(pool,key=lambda r:r['search_RankIC'])
    if args.norm_matched_direction:
        model,cp,_=load_model(2)
        diag=torch.load(previous/'diagnostics_seed2.pt',map_location='cpu',weights_only=False)
        valid=DailyData(ROOT/'milestone_work/data/opensource/csi300_dl_valid.pkl','2020-04-01','2020-06-30',purge=5)
        validation=cache(valid);del valid;gc.collect()
        recipes=[{'name':'original','family':'original','kind':'identity'}]+[
            {'name':f'norm_matched_{i}','family':'random','kind':'project_output_noise',
             'label':'stock','mode':'pc','alpha':.6,'random_seed':3000+i} for i in range(16)]
        rows=[]
        for recipe in recipes:
            state=apply(cp['model_state_dict'],recipe,diag)
            if recipe['kind']!='identity':
                target=apply(cp['model_state_dict'],{'kind':'project','label':'stock','mode':'pc','alpha':.6},diag)
                delta=sum((state[k]-cp['model_state_dict'][k]).square().sum() for k in state).sqrt()
                target_delta=sum((target[k]-cp['model_state_dict'][k]).square().sum() for k in target).sqrt()
                assert torch.allclose(delta,target_delta,rtol=1e-5,atol=1e-6)
            model.load_state_dict(state,strict=True)
            metrics,daily=score(model,validation)
            rows.append({'recipe':recipe,'search_RankIC':float(np.mean([r['RankIC'] for r in daily[:27]])),
                         'confirmation_RankIC':float(np.mean([r['RankIC'] for r in daily[27:]])), 'validation':metrics})
        dump(out/'search.json',rows)
        finalists={'norm_matched_random':max(rows,key=lambda r:r['search_RankIC'])}
    dump(out/'finalists.json',finalists)
    dump(out/'protocol.json',{'selection':'best first-half validation RankIC in each pre-existing subset; original eligible',
         'direction_controls':16,'structured_directions':16,'neuron_controls':12,'structured_neurons':12,
         'source_search':str(previous),'new_validation_evaluations':0,
         'limitations':['Additional post-hoc family analyses on already inspected test dates.',
                       'Matching candidate budget does not equal matching every perturbation norm.']})
    if args.norm_matched_direction:
        dump(out/'protocol.json',{'selection':'best first-half seed2 validation RankIC among 16 rank-one random-output updates and original',
             'reference':'v2 stock-PC alpha0.6 edit; same input direction, random unit output direction',
             'matched':'same matrices, rank-one shape and joint weight/bias Frobenius delta norm; verified numerically',
             'limitations':['Post-hoc control on already inspected test period; no fresh holdout.',
                            'Controls rotate the output perturbation; they are not random orthogonal projections.']})
    shutil.copy2(__file__,out/'controls.py')
    test=DailyData(ROOT/'milestone_work/data/opensource/csi300_dl_test.pkl','2020-07-01','2022-12-31')
    test_manifest=test.manifest;batches=cache(test);del test;gc.collect()
    prior=json.loads((previous/'results.json').read_text())
    results=[];checks=[]
    for seed in [2,0,1,3,4]:
        model,cp,source=load_model(seed);before=checksum(source)
        diag=torch.load(previous/f'diagnostics_seed{seed}.pt',map_location='cpu',weights_only=False)
        sd=out/f'seed{seed}';sd.mkdir()
        baseline=pd.read_csv(previous/f'seed{seed}/original_daily.csv').to_dict('records')
        base=next(r for r in prior['results'] if r['seed']==seed and r['method']=='original')
        results.append(base);pd.DataFrame(baseline).to_csv(sd/'original_daily.csv',index=False)
        for name,row in finalists.items():
            state=apply(cp['model_state_dict'],row['recipe'],diag)
            torch.save({'model_state_dict':state,'config':cp['config'],'edit':row['recipe'],
                        'inference_only':True,'source_sha256':before},sd/f'{name}.pt')
            model.load_state_dict(state,strict=True)
            dump(out/'status.json',{'state':'test','seed':seed,'method':name})
            metrics,daily=score(model,batches)
            assert [r['date'] for r in daily]==[r['date'] for r in baseline]
            pd.DataFrame(daily).to_csv(sd/f'{name}_daily.csv',index=False)
            r={'seed':seed,'method':name,'test':metrics,'paired':bootstrap(baseline,daily)}
            results.append(r);dump(out/'test_results.json',results);print('CONTROL TEST',json.dumps(r),flush=True)
        assert checksum(source)==before
        checks.append({'seed':seed,'source_sha256':before,'source_unchanged':True})
    dump(out/'results.json',{'protocol':json.loads((out/'protocol.json').read_text()),
          'finalists':finalists,'results':results,'test_manifest':test_manifest,'checks':checks})
    dump(out/'status.json',{'state':'complete'})


if __name__=='__main__':main()
