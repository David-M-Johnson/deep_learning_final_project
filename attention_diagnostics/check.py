"""Small mathematical checks for attention aggregation and saved full-run artifacts."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from extract import concentration
from compare_dense import sector_mass
from weighted_sectors import aggregate, rounded_rows


def main():
    a = torch.full((2,8,300,300), 1/300)
    c = concentration(a)
    assert np.allclose(c, np.arange(1,301)/300, atol=1e-6)
    a.zero_(); a[...,0] = 1
    assert np.allclose(concentration(a), 1)
    membership = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,0.]])
    uniform = torch.full((2,8,4,4), .25)
    totals, exposure, coverage = sector_mass(uniform, membership)
    assert np.allclose(totals, [[1,1],[1,0]])
    assert np.allclose(exposure, [2,1]) and np.isclose(coverage, 2/3)
    example = torch.tensor([[.1,.5,.3,.1],[.2,.1,.6,.1],
                            [.3,.2,.4,.1],[.1,.4,.3,.2]])[None,None]
    weighted, random, count = aggregate(example,membership,k=2)
    assert np.allclose(weighted,[[.875,1.125],[1,0]])
    assert np.allclose(random,[[1,1],[1,0]])
    assert np.allclose(count,[2,1])
    assert np.allclose(rounded_rows(np.array([[1/3,1/3,1/3]])).sum(1),1)
    root = Path(__file__).resolve().parent/'output'
    if (root/'seed_concentration.csv').exists():
        frame = pd.read_csv(root/'seed_concentration.csv')
        assert len(frame)==900 and not frame.duplicated(['seed','k']).any()
        for _, g in frame.groupby('seed'):
            assert np.all(np.diff(g.mass)>=-1e-9) and np.isclose(g.mass.iloc[-1],1)
        data = np.load(root/'neighbor_counts.npz')
        assert np.allclose(np.diag(data['observed']),0)
        assert np.allclose(np.diag(data['expected']),0)
        assert np.allclose(data['observed'].sum(),3*611*300*100)
        assert np.allclose(data['observed'].sum(1),data['expected'].sum(1))
    if (root/'sector_enrichment.csv').exists():
        sector = pd.read_csv(root/'sector_enrichment.csv')
        assert np.isfinite(sector.enrichment).all()
        assert np.allclose(sector.enrichment,sector.observed_edges/sector.expected_random_edges)
    if (root/'figure_sources.json').exists():
        for name, digest in json.loads((root/'figure_sources.json').read_text())['input_sha256'].items():
            assert hashlib.sha256((root.parent/name).read_bytes()).hexdigest()==digest, name
    if (root/'dense_comparison_mass.csv').exists():
        summary = pd.read_csv(root/'dense_comparison_mass.csv')
        assert np.allclose(summary.groupby(['model','query_sector']).mass_fraction.sum(),1)
        matrices = {model: g.pivot(index='query_sector', columns='neighbor_sector',
                    values='mass_fraction') for model,g in summary.groupby('model')}
        delta = pd.read_csv(root/'dense_comparison_change_pp.csv',index_col=0)
        assert np.allclose(delta,100*(matrices['Top-100']-matrices['Dense']))
        meta = json.loads((root/'dense_comparison_sources.json').read_text())
        assert not meta['partial'] and meta['test']['dates']==611 and meta['seed']==0
        for name,digest in meta['input_sha256'].items():
            # Extraction records the script revision at measurement time.
            # Later plot-only edits are fingerprinted in figure_sources below.
            if name=='attention_diagnostics/compare_dense.py':
                continue
            assert hashlib.sha256((root.parent.parent/name).read_bytes()).hexdigest()==digest,name
        for name,digest in json.loads((root/'dense_comparison_figure_sources.json').read_text())['input_sha256'].items():
            assert hashlib.sha256((root.parent.parent/name).read_bytes()).hexdigest()==digest,name
    if (root/'top100_weighted_sector_summary.csv').exists():
        weighted = pd.read_csv(root/'top100_weighted_sector_summary.csv')
        assert np.allclose(weighted.groupby('query_sector').weight_share.sum(),1)
        assert np.allclose(weighted.groupby('query_sector').random_share.sum(),1)
        assert np.allclose(weighted.enrichment,weighted.weight_share/weighted.random_share)
        shown = pd.read_csv(root/'top100_weighted_sector_display.csv',index_col=0)
        assert np.allclose(shown.sum(1),1)
        for name,digest in json.loads((root/'top100_weighted_sector_figure_sources.json').read_text())['input_sha256'].items():
            assert hashlib.sha256((root.parent.parent/name).read_bytes()).hexdigest()==digest,name
    print('Passed uniform/point-mass concentration, seed curves, non-self edges, date exposure, sector ratios.')


if __name__ == '__main__': main()
