"""Activation-guided edits with a fixed random-control budget and seed transfer."""
import argparse
import gc
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from temporal_attention.train import MASTER, DailyData, training_labels, checksum


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def load_model(seed):
    path = ROOT/f'runs/temporal_recency_seeds/temporal_seed{seed}/selected.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = MASTER(158, 256, 4, 2, .5, .5, 158, 221, 5, 'dense', 10)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    return model, checkpoint, path


def score(model, batches):
    rows = []
    model.eval()
    with torch.no_grad():
        for date, x, y in batches:
            p = model(x).numpy()
            mask = np.isfinite(y)
            if not np.isfinite(p).all() or np.std(p[mask]) == 0:
                raise ValueError('Invalid predictions')
            rows.append({'date':date, 'IC':float(np.corrcoef(p[mask], y[mask])[0,1]),
                         'RankIC':float(spearmanr(p[mask], y[mask]).statistic)})
    metrics = {}
    for key in ['IC', 'RankIC']:
        values = np.array([r[key] for r in rows])
        assert np.isfinite(values).all()
        metrics[key] = float(values.mean())
        metrics[key+'IR'] = float(values.mean()/values.std())
    return metrics, rows


def cache(data):
    batches = []
    for group in data.groups:
        x,y = data.batch(group)
        batches.append((str(group[0].date()), x, y.numpy()))
    return batches


def diagnostics(model, batches):
    """Directions and neuron statistics use only previously trained-on dates."""
    captured = {}
    handles = []
    modules = {'temporal': model.layers[2].ffn[3], 'stock':model.layers[3].ffn[3]}
    for label, module in modules.items():
        def capture(_, inputs, output, label=label):
            captured[label] = output.detach().mean(1)
            captured[label+'_neurons'] = inputs[0].detach().square().mean((0,1))
        handles.append(module.register_forward_hook(capture))
    width=model.layers[0].out_features
    sums = {k:torch.zeros(width, dtype=torch.float64) for k in modules}
    covs = {k:torch.zeros((width,width), dtype=torch.float64) for k in modules}
    neuron = {k:torch.zeros(width, dtype=torch.float64) for k in modules}
    gate_values, entropies = [], []
    with torch.no_grad():
        for _,x,y in batches:
            x,y = training_labels(x,torch.from_numpy(y))
            pred = model(x)
            # Cross-sectional rank error; no gradients or regression fitting.
            residual = torch.tensor(rankdata(pred.numpy())-rankdata(y.numpy()), dtype=torch.float64)
            residual = (residual-residual.mean())/residual.std()
            for label in modules:
                h = captured[label].double(); h = h-h.mean(0)
                sums[label] += (h*residual[:,None]).mean(0)
                covs[label] += h.T@h/len(h)
                neuron[label] += captured[label+'_neurons'].double()
            g = model.feature_gate(x[:1,-1,158:221]).squeeze(0)
            gate_values.append(g)
            # Inspect temporal QK concentration on a fixed subset of stocks.
            z = model.layers[1](model.layers[0](x[:32,:,:158]*g[None,None,:]))
            a = model.layers[2];z = a.norm1(z)
            q=a.qtrans(z).reshape(len(z),8,4,width//4).transpose(1,2)
            k=a.ktrans(z).reshape(len(z),8,4,width//4).transpose(1,2)
            age=torch.arange(7,-1,-1,dtype=z.dtype)
            logits=q@k.transpose(-1,-2)
            if model.layers[2].__class__.__module__.startswith('temporal_attention'):
                logits=logits-math.log(2)*age/4
            probs=torch.softmax(logits,dim=-1)
            entropies.append((-(probs*probs.clamp_min(1e-20).log()).sum(-1).mean((0,2))/math.log(8)).double())
    for handle in handles:handle.remove()
    result = {'directions':{}, 'neurons':{}, 'gate_features':{},
              'temporal_head_normalized_entropy':torch.stack(entropies).mean(0).tolist()}
    for label in modules:
        u=sums[label];u=u/u.norm().clamp_min(1e-12)
        _,v=torch.linalg.eigh(covs[label]);pc=v[:,-1]
        result['directions'][label]={'error':u.float(), 'pc':pc.float()}
        # Contribution proxy: activation RMS times norm of outgoing column.
        importance=neuron[label].sqrt()*modules[label].weight.double().norm(dim=0)
        result['neurons'][label]=importance.argsort(descending=True).tolist()
    gs=torch.stack(gate_values)
    result['gate_features']['mean']=gs.mean(0).argsort(descending=True).tolist()
    result['gate_features']['variation']=gs.std(0).argsort(descending=True).tolist()
    result['gate_summary']={'mean_min':float(gs.mean(0).min()),'mean_max':float(gs.mean(0).max()),
                            'normalized_entropy':float((-(gs/158)*(gs/158).clamp_min(1e-20).log()).sum(1).mean()/math.log(158))}
    return result


def candidates():
    """Fixed recipes; adaptive indices/directions come from training diagnostics."""
    recipes=[]
    def add(family,kind,**kw):
        recipes.append({'name':f'{family}_{len(recipes):03d}','family':family,'kind':kind,**kw})
    for layer,heads in [(2,4),(3,2)]:
        for factor in [.5,.8,1.2]:
            add('attention','qk',layer=layer,head=-1,factor=factor)
        for head in range(heads):
            for factor in [.5,.8]:add('attention','qk',layer=layer,head=head,factor=factor)
            for factor in [0.,.5]:add('attention','value',layer=layer,head=head,factor=factor)
    for label in ['temporal','stock']:
        for mode in ['error','pc']:
            for alpha in [.05,.15,.3,.6]:add('direction','project',label=label,mode=mode,alpha=alpha)
    for factor in [0.,.25,.5,.8,1.2]:add('gate_neuron','gate_all',factor=factor)
    for rank in ['mean','variation']:
        for count in [4,16]:
            for factor in [0.,.5]:add('gate_neuron','gate_rows',rank=rank,count=count,factor=factor)
    for label in ['temporal','stock']:
        for count in [4,16,64]:
            for factor in [0.,.5]:add('gate_neuron','neurons',label=label,count=count,factor=factor)
    # Matched controls: same families, sizes and strengths; randomized targets.
    controls=[]
    for i,r in enumerate(recipes):
        c=dict(r);c.update(name=f'random_{i:03d}',family='random',random=True,random_seed=1000+i)
        controls.append(c)
    return recipes+controls


def apply(original, recipe, diag):
    state={k:v.clone() for k,v in original.items()}
    width=state['layers.0.weight'].shape[0]
    if recipe['kind']=='identity':return state
    if recipe['kind']=='combine':
        for edit in recipe['edits']:state=apply(state,edit,diag)
        return state
    rng=np.random.default_rng(recipe.get('random_seed',0))
    random=recipe.get('random',False)
    kind=recipe['kind']
    if kind in ['qk','value']:
        layer=recipe['layer'];head=recipe['head'];heads=4 if layer==2 else 2
        if random:
            # Same row count and scaling factor, randomized output rows.
            count=width if head<0 else width//heads
            ix=torch.tensor(rng.choice(width,count,replace=False))
        else:
            ix=torch.arange(width) if head<0 else torch.arange(head*width//heads,(head+1)*width//heads)
        for part in (['qtrans','ktrans'] if kind=='qk' else ['vtrans']):
            key=f'layers.{layer}.{part}.weight';state[key][ix]*=recipe['factor']
    elif kind in ['project','project_output_noise']:
        layer=2 if recipe['label']=='temporal' else 3
        u=diag['directions'][recipe['label']][recipe['mode']]
        if random and kind=='project':
            u=torch.tensor(rng.normal(size=width),dtype=torch.float32);u=u/u.norm()
        output_direction=u
        if kind=='project_output_noise':
            output_direction=torch.tensor(rng.normal(size=width),dtype=torch.float32)
            output_direction/=output_direction.norm()
        for suffix in ['weight','bias']:
            key=f'layers.{layer}.ffn.3.{suffix}';w=state[key]
            state[key]=w-recipe['alpha']*(torch.outer(output_direction,u@w) if w.ndim==2 else output_direction*torch.dot(u,w))
    elif kind=='gate_all':
        for suffix in ['weight','bias']:
            key=f'feature_gate.trans.{suffix}'
            if random:
                # Equal tensorwise perturbation norm with a random direction.
                noise=torch.tensor(rng.normal(size=state[key].shape),dtype=state[key].dtype)
                noise*=((recipe['factor']-1)*state[key]).norm()/noise.norm()
                state[key]+=noise
            else:state[key]*=recipe['factor']
    elif kind=='gate_rows':
        ix=(rng.choice(158,recipe['count'],False).tolist() if random else diag['gate_features'][recipe['rank']][:recipe['count']])
        for suffix in ['weight','bias']:state[f'feature_gate.trans.{suffix}'][ix]*=recipe['factor']
    elif kind=='neurons':
        layer=2 if recipe['label']=='temporal' else 3
        ix=(rng.choice(width,min(width,recipe['count']),False).tolist() if random else diag['neurons'][recipe['label']][:recipe['count']])
        state[f'layers.{layer}.ffn.3.weight'][:,ix]*=recipe['factor']
    else:raise ValueError(kind)
    assert all(torch.isfinite(v).all() for v in state.values())
    return state


def bootstrap(a,b):
    d=np.array([r['RankIC'] for r in b])-np.array([r['RankIC'] for r in a])
    rng=np.random.default_rng(0);means=[];n=len(d)
    for _ in range(3000):
        starts=rng.integers(n,size=math.ceil(n/20));ix=((starts[:,None]+np.arange(20))%n).ravel()[:n]
        means.append(d[ix].mean())
    return {'delta':float(d.mean()),'ci95':np.quantile(means,[.025,.975]).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(0)
    recipes=candidates()
    if args.smoke:
        recipes=[r for r in recipes if r['kind'] in ['qk','project','gate_rows','neurons']][:1]+[
            next(r for r in recipes if r['kind']==kind) for kind in ['project','gate_rows','neurons']]
        recipes+= [next(r for r in candidates() if r['family']=='random' and r['kind']==kind) for kind in ['qk','project','gate_rows','neurons']]
    protocol={'smoke':args.smoke,'recipes':recipes,'diagnostic_training_dates':60,
              'development':'first 27 validation dates search; remaining 27 confirmation; confirmation not used to select',
              'selection':'maximum search RankIC per family, original eligible; one combination of family winners',
              'transfer_seeds':[0,1,2,3,4], 'random_seed':0, 'gradient_updates':False,
              'limits':['Source seed2 chosen by already inspected test; test exploration is not a fresh holdout.',
                        'Validation preprocessing caveat persists; search and confirmation small.',
                        'Activation rules use trained-on dates; transfer directions recomputed per seed.',
                        'Random controls match recipe counts and edit shapes, not necessarily perturbation norms.',
                        'Bootstrap conditions on selection; seed2 is not an independent transfer seed.']}
    dump(out/'protocol.json',protocol)
    shutil.copytree(ROOT/'temporal_attention',out/'source/temporal_attention',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__,out/'source/explore.py')
    model,checkpoint,source=load_model(2);original=checkpoint['model_state_dict']
    source_hash=checksum(source);shutil.copy2(source,out/'original.pt')
    data_dir=ROOT/'milestone_work/data/opensource'
    train=DailyData(data_dir/'csi300_dl_train.pkl','2008-01-01','2020-03-31',purge=5)
    train.groups=train.groups[-(3 if args.smoke else 60):];train_manifest=train.manifest
    train_manifest['diagnostic_dates']=[str(g[0].date()) for g in train.groups]
    train_batches=cache(train);del train;gc.collect()
    diag=diagnostics(model,train_batches)
    torch.save(diag,out/'diagnostics_seed2.pt')
    dump(out/'diagnostics_seed2.json',{k:v for k,v in diag.items() if k!='directions'})
    valid=DailyData(data_dir/'csi300_dl_valid.pkl','2020-04-01','2020-06-30',purge=5)
    valid_manifest=valid.manifest
    if args.smoke:valid.groups=valid.groups[:6]
    valid_batches=cache(valid);del valid;gc.collect();split=len(valid_batches)//2
    identity={'name':'original','family':'original','kind':'identity'}
    rows=[]
    for i,recipe in enumerate([identity]+recipes):
        model.load_state_dict(apply(original,recipe,diag),strict=True)
        metrics,daily=score(model,valid_batches)
        row={'recipe':recipe,'search_RankIC':float(np.mean([r['RankIC'] for r in daily[:split]])),
             'confirmation_RankIC':float(np.mean([r['RankIC'] for r in daily[split:]])), 'validation':metrics}
        rows.append(row);dump(out/'search.json',rows)
        dump(out/'status.json',{'state':'search','evaluated':i+1,'total':len(recipes)+1})
        if i%10==0:print('SEARCH',i+1,'/',len(recipes)+1,flush=True)
    winners={}
    for family in ['attention','direction','gate_neuron','random']:
        pool=[rows[0]]+[r for r in rows[1:] if r['recipe']['family']==family]
        winners[family]=max(pool,key=lambda r:r['search_RankIC'])
    combo={'name':'combined','family':'combined','kind':'combine',
           'edits':[winners[f]['recipe'] for f in ['attention','direction','gate_neuron'] if winners[f]['recipe']['kind']!='identity']}
    model.load_state_dict(apply(original,combo,diag),strict=True)
    metrics,daily=score(model,valid_batches)
    combo_row={'recipe':combo,'search_RankIC':float(np.mean([r['RankIC'] for r in daily[:split]])),
               'confirmation_RankIC':float(np.mean([r['RankIC'] for r in daily[split:]])),'validation':metrics}
    # Freeze all finalists before any test evaluation. Combined is diagnostic,
    # not selected over the other families using test feedback.
    finalists={'original':rows[0],**winners,'combined':combo_row}
    dump(out/'finalists.json',finalists)
    print('FINALISTS',json.dumps(finalists),flush=True)
    results=[]
    # Cache only the validation tensor windows; test sampler is loaded once.
    test=DailyData(data_dir/'csi300_dl_test.pkl','2020-07-01','2022-12-31')
    if args.smoke:test.groups=test.groups[:6]
    # Window cache avoids repeatedly materializing the sampler windows.
    test_batches=cache(test);test_manifest=test.manifest;del test;gc.collect()
    seeds=[2] if args.smoke else [2,0,1,3,4]
    checks=[]
    for seed in seeds:
        model,cp,source=load_model(seed);original=cp['model_state_dict'];before=checksum(source)
        diag=diagnostics(model,train_batches)
        torch.save(diag,out/f'diagnostics_seed{seed}.pt')
        original_daily=None
        for name,row in finalists.items():
            state=apply(original,row['recipe'],diag);model.load_state_dict(state,strict=True)
            seed_dir=out/f'seed{seed}';seed_dir.mkdir(exist_ok=True)
            path=seed_dir/f'{name}.pt'
            torch.save({'model_state_dict':state,'config':cp['config'],'source_sha256':before,
                        'edit':row['recipe'],'inference_only':True},path)
            restored=torch.load(path,map_location='cpu',weights_only=False)
            assert all(torch.equal(v,restored['model_state_dict'][k]) for k,v in state.items())
            model.load_state_dict(restored['model_state_dict'],strict=True)
            dump(out/'status.json',{'state':'test','seed':seed,'finalist':name})
            metrics,daily=score(model,test_batches)
            pd.DataFrame(daily).to_csv(seed_dir/f'{name}_daily.csv',index=False)
            if name=='original':original_daily=daily
            result={'seed':seed,'method':name,'test':metrics,'paired':bootstrap(original_daily,daily)}
            results.append(result);dump(out/'test_results.json',results)
            print('TEST',json.dumps(result),flush=True)
        assert checksum(source)==before
        checks.append({'seed':seed,'source_sha256':before,'source_unchanged':True,'checkpoint_reload_equal':True})
    dump(out/'results.json',{'protocol':protocol,'train_manifest':train_manifest,
         'validation_manifest':valid_manifest,'test_manifest':test_manifest,
         'source_seed2_sha256':source_hash,'finalists':finalists,'results':results,'checks':checks})
    dump(out/'status.json',{'state':'complete','smoke':args.smoke})


if __name__=='__main__':main()
