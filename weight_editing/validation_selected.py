"""Retrospective validation-only checkpoint selection and direct weight edits."""
import argparse
import gc
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys

import pandas as pd
import torch

from explore import ROOT, DailyData, apply, bootstrap, cache, candidates, checksum, diagnostics, dump, score
sys.path.insert(0,str(ROOT/'ranking loss'))
from ranking_experiment.shared import MASTER as DenseMASTER
from temporal_attention.model import MASTER as TemporalMASTER


def instantiate(path,checkpoint):
    state=checkpoint.get('model_state_dict',checkpoint.get('model'))
    if not isinstance(state,dict):raise ValueError('Unsupported checkpoint')
    config=checkpoint['config'];width=state['layers.0.weight'].shape[0]
    temporal='temporal_recency_seeds' in str(path)
    mode=config.get('mode',config.get('attention_mode','dense'))
    cls=TemporalMASTER if temporal else DenseMASTER
    model=cls(158,width,4,2,.5,.5,158,221,5,mode,config.get('k',10) or 10,
              neighbor_seed=config.get('neighbor_seed',config.get('seed',checkpoint.get('seed',0))))
    model.load_state_dict(state,strict=True);model.eval()
    return model,state,{'temporal':temporal,'width':width,'mode':mode,
                        'k':config.get('k',10),'seed':config.get('seed',checkpoint.get('seed'))}


def inventory():
    roots=['runs','ranking loss/runs','top k/runs','milestone_work/verified_reproduction/runs/controlled',
           'milestone_work/base_model/runs','david/reproduction/runs','sandbox/runs/controlled']
    for root in roots:
        for path in sorted((ROOT/root).rglob('*.pt')):
            rel=str(path.relative_to(ROOT))
            if any(word in rel.lower() for word in ['direct_weight_edit','smoke','integration','benchmark','timing','relocat']):continue
            if path.name not in ['selected.pt','last.pt','best_validation.pt','threshold_selected.pt']:continue
            yield path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(0)
    data_dir=ROOT/'milestone_work/data/opensource'
    protocol={'selection_metric':'mean daily validation RankIC; original eligible; first candidate wins ties',
      'validation':'2020-04-01--2020-06-19, same 54 dates for every checkpoint/edit',
      'scope':'available full-data original trained CSI300 snapshots; includes best-validation, last and threshold checkpoints; excludes prior direct edits, smoke/integration and unavailable checkpoints',
      'search':'142 fixed edit recipes plus original, then all pairs/triple of nontrivial structured family winners',
      'test_access':'only after selected checkpoint and selection.json are frozen; parent and selected copy evaluated once each',
      'training':False,'seed':0,
      'limitations':['Retrospective selection: prior exploration used these test dates.',
                    'Full validation reused for parent and edit selection; validation scores optimistic.',
                    'Original best-validation snapshots were originally retained by validation IC, not every epoch by RankIC.',
                    'Upstream validation preprocessing caveat persists. No fresh holdout claim.']}
    dump(out/'protocol.json',protocol)
    src=out/'source';src.mkdir()
    for name in ['validation_selected.py','explore.py']:shutil.copy2(Path(__file__).with_name(name),src/name)
    shutil.copytree(ROOT/'top k/src',src/'dense_shared',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'temporal_attention',src/'temporal_attention',ignore=shutil.ignore_patterns('__pycache__'))
    valid=DailyData(data_dir/'csi300_dl_valid.pkl','2020-04-01','2020-06-30',purge=5)
    validation_manifest=valid.manifest;validation=cache(valid);del valid;gc.collect()
    rows=[];excluded=[];seen={};best=None
    for path in inventory():
        try:
            cp=torch.load(path,map_location='cpu',weights_only=False);config=cp['config']
            if config.get('limit_dates') or config.get('max_dates') or config.get('universe','csi300')!='csi300' or config.get('data_version','opensource')!='opensource':
                excluded.append({'path':str(path),'reason':'limited dates or incompatible data/universe'});continue
            model,state,architecture=instantiate(path,cp)
            h=hashlib.sha256(json.dumps(architecture,sort_keys=True).encode())
            for k,v in sorted(state.items()):h.update(k.encode());h.update(v.numpy().tobytes())
            fingerprint=h.hexdigest()
            if fingerprint in seen:
                excluded.append({'path':str(path),'reason':'identical weights/architecture','duplicate_of':seen[fingerprint]});continue
            seen[fingerprint]=str(path)
            metrics,_=score(model,validation)
            row={'path':str(path),'sha256':checksum(path),'epoch':cp.get('epoch'),
                 'architecture':architecture,'validation':metrics}
            rows.append(row);dump(out/'checkpoint_validation.json',rows)
            if best is None or metrics['RankIC']>best['validation']['RankIC']:best=row
            dump(out/'status.json',{'state':'parent_selection','evaluated':len(rows),'best_validation_RankIC':best['validation']['RankIC']})
            print('PARENT',len(rows),str(path.relative_to(ROOT)),metrics['RankIC'],flush=True)
        except (ValueError,KeyError,RuntimeError) as error:
            excluded.append({'path':str(path),'reason':str(error)})
    dump(out/'excluded.json',excluded)
    if best is None:raise ValueError('No eligible checkpoints')
    dump(out/'parent_selection.json',best);shutil.copy2(best['path'],out/'original.pt')
    cp=torch.load(out/'original.pt',map_location='cpu',weights_only=False)
    model,original,architecture=instantiate(Path(best['path']),cp)
    print('SELECTED PARENT',json.dumps(best),flush=True)
    train=DailyData(data_dir/'csi300_dl_train.pkl','2008-01-01','2020-03-31',purge=5)
    train.groups=train.groups[-60:];train_manifest=train.manifest
    train_manifest['diagnostic_dates']=[str(g[0].date()) for g in train.groups]
    training=cache(train);del train;gc.collect()
    diag=diagnostics(model,training);torch.save(diag,out/'diagnostics.pt');del training;gc.collect()
    identity={'name':'original','family':'original','kind':'identity'}
    edit_rows=[];winner=None;winner_state=None
    def trial(recipe):
        nonlocal winner,winner_state
        state=apply(original,recipe,diag);model.load_state_dict(state,strict=True)
        metrics,daily=score(model,validation)
        row={'recipe':recipe,'validation':metrics};edit_rows.append(row)
        dump(out/'edit_validation.json',edit_rows)
        if winner is None or metrics['RankIC']>winner['validation']['RankIC']:winner,winner_state=row,state
        return row
    for i,recipe in enumerate([identity]+candidates()):
        trial(recipe)
        dump(out/'status.json',{'state':'editing','evaluated':i+1,'best_validation_RankIC':winner['validation']['RankIC']})
        if i%20==0:print('EDIT',i+1,'best validation',winner['validation']['RankIC'],flush=True)
    family=[]
    for name in ['attention','direction','gate_neuron']:
        pool=[edit_rows[0]]+[r for r in edit_rows if r['recipe']['family']==name]
        chosen=max(pool,key=lambda r:r['validation']['RankIC'])
        if chosen['recipe']['kind']!='identity':family.append(chosen['recipe'])
    for count in range(2,len(family)+1):
        for subset in itertools.combinations(family,count):
            trial({'name':'combined_'+'_'.join(r['name'] for r in subset),'family':'combined','kind':'combine','edits':list(subset)})
    selected={'model_state_dict':winner_state,'config':cp['config'],'architecture':architecture,
              'source_sha256':best['sha256'],'manual_edit':winner['recipe'],'inference_only':True}
    torch.save(selected,out/'selected_edit.pt')
    selection={'parent':best,'winner':winner,'candidates':len(edit_rows),
               'selected_checkpoint_sha256':checksum(out/'selected_edit.pt'),
               'selection_used_test_metrics':False}
    dump(out/'selection.json',selection)
    # The first test sampler access occurs below the persisted selection boundary.
    print('FROZEN VALIDATION WINNER',json.dumps(selection),flush=True)
    test=DailyData(data_dir/'csi300_dl_test.pkl','2020-07-01','2022-12-31')
    test_manifest=test.manifest;testing=cache(test);del test;gc.collect()
    tests={};dailies={}
    for name,state in [('original',original),('selected_edit',winner_state)]:
        if name=='selected_edit':
            loaded=torch.load(out/'selected_edit.pt',map_location='cpu',weights_only=False)
            assert all(torch.equal(state[k],v) for k,v in loaded['model_state_dict'].items())
            state=loaded['model_state_dict']
        model.load_state_dict(state,strict=True)
        dump(out/'status.json',{'state':'test','model':name})
        metrics,daily=score(model,testing);tests[name]=metrics;dailies[name]=daily
        pd.DataFrame(daily).to_csv(out/f'{name}_test_daily.csv',index=False)
        print('TEST',name,metrics,flush=True)
    assert checksum(Path(best['path']))==best['sha256']
    result={'protocol':protocol,'selection':selection,'validation_manifest':validation_manifest,
            'train_manifest':train_manifest,'test_manifest':test_manifest,'test':tests,
            'paired_rankic':bootstrap(dailies['original'],dailies['selected_edit']),
            'checks':{'source_unchanged':True,'checkpoint_reload_equal':True,'selection_frozen_before_test_access':True}}
    dump(out/'results.json',result);dump(out/'status.json',{'state':'complete'})


if __name__=='__main__':main()
