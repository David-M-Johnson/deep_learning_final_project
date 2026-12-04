"""Compare matched seed-0 dense and trained top-100 sector attention mass."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from extract import MASTER, DailyData, checksum, ROOT
from plot import setup, plt, TwoSlopeNorm

HERE = Path(__file__).resolve().parent
RELEASE = 'https://github.com/David-M-Johnson/deep_learning_final_project/releases/download/csi300-seed0-checkpoints-v1/'
FILES = {'Dense': 'csi300-dense-mse-seed0-training.pt',
         'Top-100': 'csi300-top100-seed0-training.pt'}


def weights(model, x):
    src = x[:, :, :158] * model.feature_gate(x[:, -1, 158:221]).unsqueeze(1)
    for layer in list(model.layers)[:3]: src = layer(src)
    layer = model.layers[3]
    z = layer.norm1(src)
    q, k = layer.qtrans(z).transpose(0,1), layer.ktrans(z).transpose(0,1)
    width = layer.d_model//layer.nhead
    # Call the actual implementation, including trained-model top-k masking.
    return torch.stack([layer.attention_weights(
        q[...,h*width:(h+1)*width] @ k[...,h*width:(h+1)*width].transpose(1,2)
        / layer.temperature) for h in range(layer.nhead)])


def sector_mass(a, membership):
    """Per-query conditional cross-stock mass to classified destinations."""
    peer = a.clone()
    peer.diagonal(dim1=-2,dim2=-1).zero_()
    peer /= peer.sum(-1,keepdim=True)
    known = membership.sum(1)
    classified_mass = (peer * known).sum(-1)
    peer *= known
    peer /= peer.sum(-1,keepdim=True)
    assert torch.isfinite(peer).all()
    totals = membership.T @ peer.mean((0,1)) @ membership
    exposure = membership.sum(0)
    return totals.double().numpy(), exposure.double().numpy(), classified_mass[..., known.bool()].mean().item()


def extract(args):
    cache = HERE/'.cache/checkpoints'
    cache.mkdir(parents=True,exist_ok=True)
    if args.download:
        import requests
        for name in ['training-manifest.json', *FILES.values()]:
            path = cache/name
            if not path.exists():
                response = requests.get(RELEASE+name,timeout=60)
                response.raise_for_status(); path.write_bytes(response.content)
    manifest = json.loads((cache/'training-manifest.json').read_text())
    expected = {row['file']:row['sha256'] for row in manifest['models']}
    data = DailyData(ROOT/'milestone_work/data/opensource/csi300_dl_test.pkl',
                     '2020-07-01','2022-12-31',limit=args.max_dates)
    published = json.loads((ROOT/'top k/results_provenance.json').read_text())
    for row in published['runs']:
        if row['model'] in {'dense', 'top100'} and row['seed']==0:
            assert row['test']['sha256']==data.manifest['sha256']
    mapping = pd.read_csv(HERE/'output/stock_sector_mapping.csv').set_index('instrument').sector.to_dict()
    sectors = sorted(set(mapping.values())-{'Unclassified'})
    codes = {s:i for i,s in enumerate(sectors)}
    all_daily, models, config_reference = [], {}, None
    torch.set_num_threads(4)
    for label, filename in FILES.items():
        path = cache/filename
        digest = checksum(path)
        assert digest==expected[filename], 'Checkpoint checksum mismatch'
        raw = torch.load(path,map_location='cpu',weights_only=False)
        config = raw['config']
        assert config['seed']==0 and config['width']==256 and config['limit_dates'] is None
        comparable = {key:config[key] for key in [
            'width','seed','epochs','stop_loss','stock_features','market_features',
            'lookback','lr','beta','dropout','temporal_heads','stock_heads','label_policy']}
        comparable['splits'] = {split:{key:raw['manifest'][split][key]
            for key in ['sha256','selected_start','selected_end','dates']}
            for split in ['train','validation']}
        if config_reference is None: config_reference = comparable
        else: assert comparable==config_reference, 'Unmatched model protocols'
        if label=='Dense': assert config['ranking_weight']==0
        else: assert config['mode']=='topk' and config['k']==100
        model = MASTER(158,256,4,2,.5,.5,158,221,5,
                       attention_mode='dense' if label=='Dense' else 'topk',k=100).eval()
        model.load_state_dict(raw['model_state_dict'],strict=True)
        aggregate = np.zeros((len(sectors),len(sectors)),dtype=np.float64)
        exposures = np.zeros(len(sectors),dtype=np.float64)
        self_mass, coverage = [], []
        with torch.inference_mode():
            for number, group in enumerate(data.groups):
                x,_ = data.batch(group)
                a = weights(model,x)
                assert torch.isfinite(a).all() and torch.allclose(a.sum(-1),torch.ones_like(a.sum(-1)),atol=1e-6)
                if label=='Top-100': assert ((a>0).sum(-1)==100).all()
                if number==0:
                    native=[]
                    handles=[d.register_forward_pre_hook(lambda m,v:native.append(v[0].clone()))
                             for d in model.layers[3].attn_dropout]
                    model(x)
                    for handle in handles: handle.remove()
                    assert torch.allclose(a,torch.stack(native),atol=1e-7)
                identifiers=data.index[group[1]:group[1]+group[2]].get_level_values('instrument')
                indices=torch.tensor([codes.get(mapping.get(s),-1) for s in identifiers])
                membership=torch.zeros((len(indices),len(sectors)))
                eligible=indices>=0
                membership[eligible,indices[eligible]]=1
                totals, exposure, covered = sector_mass(a,membership)
                aggregate+=totals; exposures+=exposure
                self_mass.append(a.diagonal(dim1=-2,dim2=-1).mean().item());coverage.append(covered)
                for i,source in enumerate(sectors):
                    if exposure[i]:
                        all_daily.extend({'model':label,'seed':0,'date':str(group[0].date()),
                            'query_sector':source,'neighbor_sector':target,
                            'mass_sum':float(totals[i,j]),'query_stocks':int(exposure[i])}
                            for j,target in enumerate(sectors))
                if (number+1)%200==0: print(f'{label}: {number+1}/{len(data.groups)} dates',flush=True)
        fraction=aggregate/exposures[:,None]
        assert np.allclose(fraction.sum(1),1,atol=1e-6)
        models[label]={'checkpoint_url':RELEASE+filename,'sha256':digest,'epoch':raw['epoch'],
            'self_mass':float(np.mean(self_mass)),
            'classified_target_peer_mass':float(np.mean(coverage)),
            'same_sector_mass':float(np.trace(aggregate)/exposures.sum())}
        print(label,models[label],flush=True)
    # Compact sufficient statistics retain date-level variation, without saving N^2 attention tensors.
    pd.DataFrame(all_daily).to_csv(args.output/'dense_comparison_daily.csv.gz',index=False)
    provenance={'partial':args.max_dates is not None,'test':data.manifest,'seed':0,
        'models':models,'matched_protocol':config_reference,
        'analysis':'Actual separately trained dense and top-100 models. Remove self, condition each query/head/time on classified destinations, then average heads/times and pool query-stock exposures within each source sector over dates. Each heatmap row sums to 1.',
        'comparison':'Percentage-point difference Top-100 minus Dense; no random-neighbor normalization.',
        'limitations':'Single matched seed, not multi-seed uncertainty; fixed CSRC 2021-Q3 snapshot applied retrospectively; project broad sectors, not GICS. Differences include retraining and masking, not a causal masking ablation.',
        'input_sha256':{str(p.relative_to(ROOT)):checksum(p) for p in [
            Path(__file__),ROOT/'top k/src/model.py',HERE/'output/stock_sector_mapping.csv',
            HERE/'industry_sectors.csv',HERE/'sector_sources.json',
            ROOT/'top k/results_provenance.json']},
        'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__}
    (args.output/'dense_comparison_sources.json').write_text(json.dumps(provenance,indent=2)+'\n')


def draw(output):
    meta=json.loads((output/'dense_comparison_sources.json').read_text())
    assert not meta['partial'] and meta['test']['dates']==611
    daily=pd.read_csv(output/'dense_comparison_daily.csv.gz')
    grouped=daily.groupby(['model','query_sector','neighbor_sector'])[['mass_sum','query_stocks']].sum()
    grouped['mass_fraction']=grouped.mass_sum/grouped.query_stocks
    summary=grouped.reset_index()
    summary.to_csv(output/'dense_comparison_mass.csv',index=False)
    sectors=sorted(summary.query_sector.unique())
    matrices=[summary[summary.model==model].pivot(index='query_sector',columns='neighbor_sector',
        values='mass_fraction').reindex(index=sectors,columns=sectors).to_numpy()*100
        for model in ['Dense','Top-100']]
    assert all(np.allclose(m.sum(1),100,atol=1e-4) for m in matrices)
    delta=matrices[1]-matrices[0]
    pd.DataFrame(delta,index=pd.Index(sectors,name='query_sector'),columns=sectors).to_csv(output/'dense_comparison_change_pp.csv')
    setup()
    fig,axes=plt.subplots(1,3,figsize=(9.0,3.75),sharey=True,layout='constrained')
    vmax=max(m.max() for m in matrices)
    limit=max(.1,float(np.abs(delta).max()))
    for ax,values,title in zip(axes,[*matrices,delta],['Dense MSE control','Trained top-100','Top-100 minus dense']):
        difference=ax is axes[2]
        im=ax.imshow(values,cmap='RdBu_r' if difference else 'Blues',
            norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit) if difference else None,
            vmin=None if difference else 0,vmax=None if difference else vmax)
        for i in range(len(sectors)):
            for j in range(len(sectors)):
                value=values[i,j]
                bright=abs(value)>.65*limit if difference else value>.6*vmax
                display = ('0.0' if abs(value)<.05 else f'{value:+.1f}') if difference else f'{value:.1f}'
                ax.text(j,i,display,
                        ha='center',va='center',fontsize=5.2,color='white' if bright else '#222222')
        ax.set_title(title,fontsize=9,pad=8)
        ax.set_xticks(range(len(sectors)),sectors,rotation=55,ha='right',rotation_mode='anchor')
        ax.set_yticks(range(len(sectors)),sectors)
        ax.tick_params(length=0,labelsize=7)
        ax.set_xlabel('Neighbor sector',fontsize=9)
        if difference:
            delta_im=im
        else:
            mass_im=im
    axes[0].set_ylabel('Query sector',fontsize=9)
    cbar=fig.colorbar(mass_im,ax=axes[:2],location='bottom',shrink=.8,pad=.02,aspect=40)
    cbar.set_ticks([0,5,10,15,20])
    cbar.set_label('Cross-stock attention mass (%)',fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    cbar=fig.colorbar(delta_im,ax=axes[2],location='bottom',shrink=.8,pad=.02,aspect=20)
    cbar.set_ticks([-.8,-.4,0,.4,.8])
    cbar.set_label('Change (percentage points)',fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    for ext in ['png','svg','pdf']:
        fig.savefig(output/f'dense_vs_top100_sector_mass.{ext}',dpi=600,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    caption=('Sector-level attention mass in matched width-256 dense MSE-control and trained '
        'top-100 MASTER checkpoints, seed 0, evaluated on all 611 CSI300 test dates '
        '(2020-07-01 to 2022-12-30). The first two panels share a percentage scale; '
        'the third shows Top-100 minus Dense in percentage points, without a random-neighbor baseline. '
        'For each query/head/timestep, remove self-attention and renormalize over classified destination stocks; '
        'average two heads/eight timesteps and pool equally weighted query-stock exposures within each source sector '
        'over dates. Every mass row sums to 100%. The sparse model uses its actual top-100 mask (self is eligible '
        'within k before analysis), rather than truncating a dense model after training. Source and destination '
        'classifications use the same fixed CSRC 2021-Q3 snapshot and explicit project broad-sector grouping '
        'as the earlier diagnostic. Unclassified endpoints are excluded; the labels are retrospective, not '
        'date-by-date historical sectors. These are separate trained models; differences combine learning and '
        'masking. This single-seed descriptive comparison has no seed uncertainty or significance claim. '
        'The dense control is the extension runner\'s released seed-0 control, not the canonical three-seed '
        'baseline used in the earlier concentration figure. Checkpoint checksums and matched protocol are '
        'recorded in dense_comparison_sources.json.\n')
    (output/'dense_comparison_caption.txt').write_text(caption)
    inputs=[HERE/'compare_dense.py',output/'dense_comparison_sources.json',output/'dense_comparison_daily.csv.gz']
    (output/'dense_comparison_figure_sources.json').write_text(json.dumps({
        'input_sha256':{str(p.relative_to(ROOT)):checksum(p) for p in inputs}},indent=2)+'\n')
    print('Largest absolute cell change:',float(np.abs(delta).max()),'percentage points')
    print('Same-sector mass:',{k:v['same_sector_mass'] for k,v in meta['models'].items()})


def draw_difference(output):
    """Standalone direct-comparison panel; no title or other model panels."""
    frame = pd.read_csv(output/'dense_comparison_change_pp.csv',index_col=0)
    values = frame.to_numpy()
    setup()
    limit = max(.1, float(np.abs(values).max()))
    fig, ax = plt.subplots(figsize=(6.4,5.4),layout='constrained')
    image = ax.imshow(values,cmap='RdBu_r',
        norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit))
    for i in range(len(frame)):
        for j in range(len(frame.columns)):
            value = values[i,j]
            label = '0.0' if abs(value)<.05 else f'{value:+.1f}'
            ax.text(j,i,label,ha='center',va='center',fontsize=8,
                    color='white' if abs(value)>.65*limit else '#222222')
    ax.set_xticks(range(len(frame.columns)),frame.columns,rotation=45,
                  ha='right',rotation_mode='anchor')
    ax.set_yticks(range(len(frame)),frame.index)
    ax.tick_params(length=0,labelsize=9)
    ax.set_xlabel('Neighbor sector',labelpad=8)
    ax.set_ylabel('Query sector',labelpad=8)
    bar = fig.colorbar(image,ax=ax,shrink=.8,pad=.035)
    bar.set_ticks([-.8,-.4,0,.4,.8])
    bar.set_label('Top-100 minus dense (percentage points)',fontsize=9)
    bar.ax.tick_params(labelsize=8)
    fig.savefig(output/'top100_minus_dense.png',dpi=600,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    (output/'top100_minus_dense_sources.json').write_text(json.dumps({
        'input_sha256':{str(path.relative_to(ROOT)):checksum(path) for path in [
            HERE/'compare_dense.py',output/'dense_comparison_change_pp.csv']}},indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--difference-only',action='store_true',help='Export only the standalone Top-100 minus Dense PNG')
    p.add_argument('--extract',action='store_true')
    p.add_argument('--download',action='store_true',help='Download trusted public project checkpoints to ignored cache')
    p.add_argument('--max-dates',type=int,default=None,help='Extraction smoke only; no paper plot')
    p.add_argument('--output',type=Path,default=HERE/'output')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.difference_only:
        draw_difference(args.output)
        return
    if args.extract: extract(args)
    if args.max_dates is None: draw(args.output)


if __name__=='__main__': main()
