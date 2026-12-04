"""Post-hoc dense attention diagnostics; no training or model selection."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'top k'))
from src.model import MASTER
from src.train import DailyData, checksum


def attention(model, x):
    """Exactly reconstruct pre-dropout dense inter-stock weights, [H,T,N,N]."""
    src = x[:, :, :158] * model.feature_gate(x[:, -1, 158:221]).unsqueeze(1)
    for layer in list(model.layers)[:3]:
        src = layer(src)
    layer = model.layers[3]
    z = layer.norm1(src)
    q = layer.qtrans(z).transpose(0, 1)
    k = layer.ktrans(z).transpose(0, 1)
    width = layer.d_model // layer.nhead
    return torch.stack([
        torch.softmax(q[..., h*width:(h+1)*width] @
                      k[..., h*width:(h+1)*width].transpose(1, 2) / layer.temperature, -1)
        for h in range(layer.nhead)])


def concentration(a):
    assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)), atol=1e-6)
    assert torch.isfinite(a).all() and (a >= 0).all()
    cumulative = a.sort(-1, descending=True).values.double().cumsum(-1)
    return cumulative.mean((0, 1, 2)).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-dates', type=int, default=None, help='Smoke only; output marked partial')
    p.add_argument('--output', type=Path, default=HERE/'output')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    data = DailyData(ROOT/'milestone_work/data/opensource/csi300_dl_test.pkl',
                     '2020-07-01', '2022-12-31', limit=args.max_dates)
    stocks = sorted({str(stock) for _, start, n in data.groups
                     for stock in data.index[start:start+n].get_level_values('instrument')})
    lookup = {s: i for i, s in enumerate(stocks)}
    edges = np.zeros((len(stocks), len(stocks)), dtype=np.float64)
    expected = edges.copy()
    records, sources = [], {}
    for seed in range(3):
        path = ROOT/f'milestone_work/verified_reproduction/runs/controlled/width256-seed{seed}/seed-{seed}/threshold_selected.pt'
        raw = torch.load(path, map_location='cpu', weights_only=False)
        assert raw['seed'] == seed and raw['config']['width'] == 256
        model = MASTER(158, 256, 4, 2, .5, .5, 158, 221, 5).eval()
        model.load_state_dict(raw['model'], strict=True)
        sources[str(path.relative_to(ROOT))] = checksum(path)
        with torch.inference_mode():
            for number, group in enumerate(data.groups):
                x, _ = data.batch(group)
                a = attention(model, x)
                if number == 0:
                    # Verify reconstruction against actual weights fed to dropout.
                    native = []
                    handles = [d.register_forward_pre_hook(lambda m, v: native.append(v[0].clone()))
                               for d in model.layers[3].attn_dropout]
                    model(x)
                    for h in handles: h.remove()
                    assert torch.allclose(a, torch.stack(native), atol=1e-7)
                curve = concentration(a)
                diagonal = a.diagonal(dim1=-2, dim2=-1)
                other = a.clone()
                other.diagonal(dim1=-2, dim2=-1).zero_()
                other /= other.sum(-1, keepdim=True)
                # Remove one zero diagonal from each row before cumulative sorting.
                other_curve = concentration(other)[:-1]
                records.extend({'seed': seed, 'date': str(group[0].date()), 'k': k+1,
                                'mass': float(value), 'uniform_mass': (k+1)/a.shape[-1],
                                'nonself_mass': float(other_curve[k]) if k < len(other_curve) else np.nan,
                                'self_mass': float(diagonal.mean())}
                               for k, value in enumerate(curve))
                # Exactly 100 non-self neighbors per query/head/time.
                scores = a.clone()
                scores.diagonal(dim1=-2, dim2=-1).fill_(-float('inf'))
                selected = scores.topk(100, dim=-1).indices
                counts = torch.zeros_like(a).scatter_(-1, selected, 1).mean((0, 1)).numpy()
                ids = [lookup[str(s)] for s in data.index[group[1]:group[1]+group[2]].get_level_values('instrument')]
                edges[np.ix_(ids, ids)] += counts
                random = np.full(counts.shape, 100/(len(ids)-1))
                np.fill_diagonal(random, 0)
                expected[np.ix_(ids, ids)] += random
                if (number+1) % 100 == 0:
                    print(f'seed {seed}: {number+1}/{len(data.groups)} dates', flush=True)
        print(f'Completed seed {seed}', flush=True)
    daily = pd.DataFrame(records)
    daily[daily.k.isin([1, 50, 100, 300])].to_csv(args.output/'daily_highlights.csv', index=False)
    daily.groupby(['seed', 'k'], as_index=False)[['mass', 'uniform_mass', 'nonself_mass', 'self_mass']].mean().to_csv(args.output/'seed_concentration.csv', index=False)
    np.savez_compressed(args.output/'neighbor_counts.npz', stocks=np.array(stocks),
                        observed=edges, expected=expected)
    meta = {'partial': args.max_dates is not None, 'seeds': [0, 1, 2], 'test': data.manifest,
            'checkpoint_sha256': sources, 'extract_sha256': checksum(Path(__file__)),
            'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
            'aggregation': 'Equal query stocks, two heads, eight input timesteps within each date; equal dates within seeds; equal seeds.',
            'concentration': 'Dense row-softmax weights before dropout; top-k includes self if selected. Conditional non-self curve renormalizes after excluding self.',
            'structure': 'Top 100 non-self neighbors of dense baseline, not a retrained top-100 model. Directed binary edge counts averaged over heads/times; summed over seed/date/query. Expected counts are uniform 100/(N-1) for eligible non-self pairs.',
            'model_source': 'Existing project adaptation top k/src/model.py; Li et al. AAAI 2024; upstream de8f58557096abde4216a701b35fc4368158d111; MIT, top k/THIRD_PARTY_MASTER_LICENSE'}
    (args.output/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
