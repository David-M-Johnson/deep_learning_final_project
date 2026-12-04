"""Top-100 sector weight shares with colors centered on uniform random allocation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extract import attention, MASTER, DailyData, ROOT, checksum
from plot import setup, plt, TwoSlopeNorm

HERE = Path(__file__).resolve().parent


def aggregate(a, membership, k=100):
    """Select non-self top-k first; condition retained weights on known key sectors."""
    scores = a.clone()
    scores.diagonal(dim1=-2, dim2=-1).fill_(-float('inf'))
    indices = scores.topk(k, dim=-1).indices
    kept = torch.zeros_like(a).scatter_(-1, indices, a.gather(-1, indices))
    known = membership.sum(1)
    kept *= known
    assert (kept.sum(-1)>0).all()
    kept /= kept.sum(-1, keepdim=True)
    total = membership.T @ kept.mean((0,1)) @ membership
    # Uniform allocation over classified non-self stocks. Also equals the expected
    # sector share of uniformly selected, equally weighted k non-self keys.
    uniform = known.expand(len(known), -1).clone()
    uniform.diagonal().zero_()
    uniform /= uniform.sum(-1, keepdim=True)
    expected = membership.T @ uniform @ membership
    exposure = membership.sum(0)
    assert torch.allclose(total.sum(1), exposure, atol=1e-4)
    assert torch.allclose(expected.sum(1), exposure, atol=1e-4)
    return total.double().numpy(), expected.double().numpy(), exposure.double().numpy()


def rounded_rows(values, decimals=3):
    """Largest-remainder rounding so displayed rows, as well as raw rows, sum to 1."""
    scale = 10**decimals
    scaled = values*scale
    units = np.floor(scaled).astype(int)
    for row in range(len(units)):
        remainder = scale-int(units[row].sum())
        order = np.argsort(-(scaled[row]-units[row]), kind='stable')
        units[row,order[:remainder]] += 1
    assert (units.sum(1)==scale).all()
    return units/scale


def extract(args):
    torch.set_num_threads(4)
    data = DailyData(ROOT/'milestone_work/data/opensource/csi300_dl_test.pkl',
                     '2020-07-01','2022-12-31',limit=args.max_dates)
    mapping = pd.read_csv(HERE/'output/stock_sector_mapping.csv').set_index('instrument').sector.to_dict()
    sectors = sorted(set(mapping.values())-{'Unclassified'})
    codes = {sector:i for i,sector in enumerate(sectors)}
    records, checkpoints = [], {}
    for seed in range(3):
        path = ROOT/f'milestone_work/verified_reproduction/runs/controlled/width256-seed{seed}/seed-{seed}/threshold_selected.pt'
        raw = torch.load(path,map_location='cpu',weights_only=False)
        assert raw['seed']==seed and raw['config']['width']==256
        model = MASTER(158,256,4,2,.5,.5,158,221,5).eval()
        model.load_state_dict(raw['model'],strict=True)
        checkpoints[str(path.relative_to(ROOT))] = checksum(path)
        total = np.zeros((len(sectors),len(sectors)),dtype=np.float64)
        expected = total.copy()
        exposure = np.zeros(len(sectors),dtype=np.float64)
        with torch.inference_mode():
            for number,group in enumerate(data.groups):
                x,_ = data.batch(group)
                a = attention(model,x)
                if number==0:
                    native=[]
                    handles=[d.register_forward_pre_hook(lambda m,v:native.append(v[0].clone()))
                             for d in model.layers[3].attn_dropout]
                    model(x)
                    for handle in handles: handle.remove()
                    assert torch.allclose(a,torch.stack(native),atol=1e-7)
                identifiers=data.index[group[1]:group[1]+group[2]].get_level_values('instrument')
                indices=torch.tensor([codes.get(mapping.get(stock),-1) for stock in identifiers])
                membership=torch.zeros((len(indices),len(sectors)))
                valid=indices>=0
                membership[valid,indices[valid]]=1
                current,random,count=aggregate(a,membership)
                total+=current; expected+=random; exposure+=count
                if (number+1)%200==0: print(f'seed {seed}: {number+1}/{len(data.groups)} dates',flush=True)
        for i,query in enumerate(sectors):
            for j,key in enumerate(sectors):
                records.append({'seed':seed,'query_sector':query,'key_sector':key,
                    'mass_sum':total[i,j],'random_mass_sum':expected[i,j],
                    'query_exposures':exposure[i],'weight_share':total[i,j]/exposure[i],
                    'random_share':expected[i,j]/exposure[i]})
        print(f'Completed seed {seed}',flush=True)
    pd.DataFrame(records).to_csv(args.output/'top100_weighted_sector_seeds.csv',index=False)
    meta={'partial':args.max_dates is not None,'seeds':[0,1,2],'k':100,'test':data.manifest,
          'checkpoint_sha256':checkpoints,
          'analysis':'Dense baseline top-100 non-self keys selected per query/head/time; sum retained softmax weights by sector, excluding unknown keys and renormalizing each query to 1. Pool query-stock/date exposures within source sector, average heads/times and then seeds.',
          'random_baseline':'Uniform allocation over eligible classified non-self key stocks, accounting for daily sector availability. It does NOT retain original learned weights on randomly sampled keys.',
          'classification':'Fixed retrospective CSRC 2021-Q3 snapshot and project broad-sector grouping; not GICS.',
          'input_sha256':{str(p.relative_to(ROOT)):checksum(p) for p in [
              Path(__file__),HERE/'extract.py',ROOT/'top k/src/model.py',
              HERE/'output/stock_sector_mapping.csv',HERE/'industry_sectors.csv',HERE/'sector_sources.json']},
          'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__}
    (args.output/'top100_weighted_sector_sources.json').write_text(json.dumps(meta,indent=2)+'\n')


def draw(output):
    meta=json.loads((output/'top100_weighted_sector_sources.json').read_text())
    assert not meta['partial'] and meta['test']['dates']==611
    frame=pd.read_csv(output/'top100_weighted_sector_seeds.csv')
    grouped=frame.groupby(['query_sector','key_sector'])
    summary=grouped.agg(weight_share=('weight_share','mean'),sample_sd=('weight_share','std'),
                        random_share=('random_share','mean'),n_seeds=('seed','size')).reset_index()
    summary['enrichment']=summary.weight_share/summary.random_share
    summary.to_csv(output/'top100_weighted_sector_summary.csv',index=False)
    shares=summary.pivot(index='query_sector',columns='key_sector',values='weight_share')
    enrichment=summary.pivot(index='query_sector',columns='key_sector',values='enrichment').reindex(
        index=shares.index,columns=shares.columns)
    assert np.allclose(shares.sum(1),1,atol=1e-6)
    expected=summary.pivot(index='query_sector',columns='key_sector',values='random_share')
    assert np.allclose(expected.sum(1),1,atol=1e-6)
    shown=rounded_rows(shares.to_numpy())
    pd.DataFrame(shown,index=shares.index,columns=shares.columns).to_csv(output/'top100_weighted_sector_display.csv')
    logs=np.log2(enrichment.to_numpy())
    assert np.isfinite(logs).all()
    limit=max(.5,float(np.abs(logs).max()))
    setup()
    fig,ax=plt.subplots(figsize=(6.7,5.5),layout='constrained')
    im=ax.imshow(logs,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit))
    for i in range(len(shares)):
        for j in range(len(shares.columns)):
            ax.text(j,i,f'{shown[i,j]:.3f}',ha='center',va='center',fontsize=7,
                    color='white' if abs(logs[i,j])>.65*limit else '#222222')
    ax.set_xticks(range(len(shares.columns)),shares.columns,rotation=45,ha='right',rotation_mode='anchor')
    ax.set_yticks(range(len(shares)),shares.index)
    ax.tick_params(length=0,labelsize=9)
    ax.set_xlabel('Key stock sector',fontsize=15,labelpad=8)
    ax.set_ylabel('Query stock sector',fontsize=15,labelpad=8)
    bar=fig.colorbar(im,ax=ax,shrink=.77,pad=.035)
    tick_logs=np.array([-limit,-limit/2,0,limit/2,limit])
    bar.set_ticks(tick_logs)
    bar.set_ticklabels([f'{2**tick:.2f}' for tick in tick_logs])
    bar.set_label('Weight share / random expectation',fontsize=15,labelpad=14)
    bar.ax.tick_params(labelsize=8)
    fig.savefig(output/'top100_weighted_sectors_vs_random.png',dpi=600,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    caption=('Sector allocation of the normalized top-100 attention weights extracted from dense MASTER. '
        'Cell values sum retained softmax weights by key sector, normalized so each query-sector row sums to 1; '
        'colors show that share divided by its expectation under uniform allocation over eligible non-self stocks '
        '(neutral color = 1). Thus numerical cell labels are weight shares, while the colorbar is an enrichment ratio. '
        'Top 100 non-self keys are selected per query/head/timestep, unclassified destinations are excluded, '
        'and retained weights are renormalized per query. Results average two heads/eight timesteps, pool '
        'query-stock/date exposures within source sectors and average three canonical dense seeds over '
        '611 CSI300 test dates (July 2020-December 2022). CSRC 2021-Q3 sectors are retrospectively grouped. '
        'Displayed shares use row-preserving rounding to three decimals; full-precision means and sample SD '
        'across seeds are supplied separately. The reference is uniform random allocation, not random key '
        'selection weighted by the original learned attention.\n')
    (output/'top100_weighted_sector_caption.txt').write_text(caption)
    inputs=[HERE/'weighted_sectors.py',output/'top100_weighted_sector_sources.json',output/'top100_weighted_sector_seeds.csv']
    (output/'top100_weighted_sector_figure_sources.json').write_text(json.dumps({
        'input_sha256':{str(p.relative_to(ROOT)):checksum(p) for p in inputs}},indent=2)+'\n')
    print('Weight share row sums:',shares.sum(1).round(8).to_dict())
    print('Enrichment range:',float(enrichment.min().min()),float(enrichment.max().max()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extract',action='store_true')
    p.add_argument('--max-dates',type=int)
    p.add_argument('--output',type=Path,default=HERE/'output')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.extract: extract(args)
    if args.max_dates is None: draw(args.output)


if __name__=='__main__': main()
