"""Noise-aware, multi-seed validation-only parent and direct-weight-edit selection.

Pre-registered rule (written to protocol.json before any evaluation):
  parent  -- only final `last.pt` snapshots are eligible, because best_validation /
             selected / threshold snapshots were already chosen on this validation
             window during training. Snapshots are grouped by training configuration;
             groups with >=3 distinct seeds compete on mean validation RankIC.
  edits   -- each fixed structured recipe is applied to every seed of the chosen
             group (diagnostics recomputed per seed from the last 60 training dates).
             Random controls are scored but are not eligible to win. A recipe is
             eligible only if its paired validation RankIC gain is positive on every
             seed, positive in both validation halves (seed-pooled), has a seed-pooled
             circular block-bootstrap 95% lower bound > 0, and exceeds the best
             random-control mean gain. The eligible recipe (or pair/triple of eligible
             family winners, under the same rule) with the largest mean gain wins;
             otherwise the original is kept.
  test    -- touched only after selection.json and per-seed checkpoints are frozen.
"""
import argparse
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd
import torch

from explore import ROOT, DailyData, apply, cache, candidates, checksum, diagnostics, dump, score
from validation_selected import instantiate, inventory

DATA = ROOT/'milestone_work/data/opensource'
FAMILIES = ['attention', 'direction', 'gate_neuron']


def group_key(path):
    return re.sub(r'seed[-_]?\d+', 'seed*', str(path.relative_to(ROOT)))


def block_bootstrap(diff, block, reps, seed=0):
    """Circular moving-block bootstrap of the mean of a 1-D daily series."""
    rng = np.random.default_rng(seed); n = len(diff); means = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(n, size=math.ceil(n/block))
        ix = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
        means[i] = diff[ix].mean()
    return means


def gain_stats(daily_by_seed, base_by_seed, block=5, reps=3000):
    """daily arrays: seed -> (dates,) RankIC. Dates are shared across seeds."""
    d = np.stack([daily_by_seed[s]-base_by_seed[s] for s in sorted(base_by_seed)])  # seeds x dates
    pooled = d.mean(0); half = len(pooled)//2
    boot = block_bootstrap(pooled, block, reps)
    return {'mean_gain': float(pooled.mean()),
            'seed_gain': [float(x) for x in d.mean(1)],
            'half_gain': [float(pooled[:half].mean()), float(pooled[half:].mean())],
            'lower95': float(np.quantile(boot, .025)), 'upper95': float(np.quantile(boot, .975))}


def passes(st, random_bar):
    return (min(st['seed_gain']) > 0 and min(st['half_gain']) > 0 and st['lower95'] > 0
            and st['mean_gain'] > random_bar)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--min-seeds', type=int, default=3)
    a = p.parse_args()
    out = a.output; out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4); torch.manual_seed(0)
    protocol = {
        'version': 2,
        'parent_rule': f'last.pt snapshots only; group by configuration path; groups with >={a.min_seeds} distinct seeds; maximize mean validation RankIC',
        'edit_rule': 'structured recipes only; positive paired gain on every seed and both validation halves; seed-pooled circular block bootstrap (5-date blocks, 3000 reps, seed 0) 95% lower bound > 0; mean gain > best random-control mean gain; maximize mean gain; then pairs/triple of eligible family winners under the same rule; otherwise original',
        'validation': '2020-04-01--2020-06-19, 54 dates, 5 tail dates purged; halves are first/last 27 dates',
        'diagnostics': 'last 60 purged training dates, recomputed per seed',
        'test': '2020-07-01--2022-12-30, 611 dates; accessed once after selection is frozen; original and selected scored on every group seed; joint paired 20-date block bootstrap, 5000 reps, seed 0',
        'training': False,
        'motivation': 'v1 (single best checkpoint + max of 147 edits on 54 dates) selected an in-training validation-selected snapshot and an edit that lowered test RankIC by 0.57 pp. This rule was designed after seeing that v1 test result.',
        'limitations': ['Test dates were inspected by earlier exploration and by v1; not a fresh holdout.',
                        'Validation window is short (54 dates) and its model ranking disagrees with test across prior runs.',
                        'Upstream validation preprocessing caveat persists.'],
    }
    dump(out/'protocol.json', protocol)
    src = out/'source'; src.mkdir()
    for name in ['validation_selected_v2.py', 'validation_selected.py', 'explore.py']:
        shutil.copy2(Path(__file__).with_name(name), src/name)

    valid = DailyData(DATA/'csi300_dl_valid.pkl', '2020-04-01', '2020-06-30', purge=5)
    validation_manifest = valid.manifest; validation = cache(valid); del valid; gc.collect()

    # ---- Parent group selection (validation only) ----
    rows, excluded, seen = [], [], {}
    for path in inventory():
        if path.name != 'last.pt':
            continue
        try:
            cp = torch.load(path, map_location='cpu', weights_only=False); config = cp['config']
            if (config.get('limit_dates') or config.get('max_dates') or config.get('universe', 'csi300') != 'csi300'
                    or config.get('data_version', 'opensource') != 'opensource'):
                excluded.append({'path': str(path), 'reason': 'limited dates or incompatible data/universe'}); continue
            model, state, arch = instantiate(path, cp)
            h = hashlib.sha256(json.dumps(arch, sort_keys=True).encode())
            for k, v in sorted(state.items()): h.update(k.encode()); h.update(v.numpy().tobytes())
            if h.hexdigest() in seen:
                excluded.append({'path': str(path), 'reason': 'duplicate', 'of': seen[h.hexdigest()]}); continue
            seen[h.hexdigest()] = str(path)
            metrics, _ = score(model, validation)
            rows.append({'path': str(path), 'group': group_key(path), 'sha256': checksum(path),
                         'epoch': cp.get('epoch'), 'architecture': arch, 'validation': metrics})
            print('PARENT', len(rows), group_key(path), round(metrics['RankIC'], 5), flush=True)
        except (ValueError, KeyError, RuntimeError) as error:
            excluded.append({'path': str(path), 'reason': str(error)})
    dump(out/'checkpoint_validation.json', rows); dump(out/'excluded.json', excluded)
    groups = {}
    for r in rows:
        groups.setdefault(r['group'], []).append(r)
    ranking = []
    for key, members in groups.items():
        seeds = {m['architecture']['seed'] for m in members}
        ranking.append({'group': key, 'seeds': sorted(seeds), 'n': len(members),
                        'mean_validation_RankIC': float(np.mean([m['validation']['RankIC'] for m in members])),
                        'eligible': len(seeds) >= a.min_seeds and len(seeds) == len(members)})
    ranking.sort(key=lambda g: -g['mean_validation_RankIC'])
    dump(out/'group_ranking.json', ranking)
    chosen = next(g for g in ranking if g['eligible'])
    members = sorted(groups[chosen['group']], key=lambda m: m['architecture']['seed'])
    print('SELECTED GROUP', json.dumps(chosen), flush=True)

    # ---- Per-seed diagnostics and full candidate sweep (validation only) ----
    train = DailyData(DATA/'csi300_dl_train.pkl', '2008-01-01', '2020-03-31', purge=5)
    train.groups = train.groups[-60:]; train_manifest = train.manifest
    training = cache(train); del train; gc.collect()
    recipes = [{'name': 'original', 'family': 'original', 'kind': 'identity'}]+candidates()
    seeds = {}
    for m in members:
        s = m['architecture']['seed']; seed_dir = out/f'seed{s}'; seed_dir.mkdir()
        shutil.copy2(m['path'], seed_dir/'original.pt')
        cp = torch.load(seed_dir/'original.pt', map_location='cpu', weights_only=False)
        model, original, arch = instantiate(Path(m['path']), cp)
        diag = diagnostics(model, training); torch.save(diag, seed_dir/'diagnostics.pt')
        seeds[s] = {'model': model, 'original': original, 'diag': diag, 'cp': cp, 'arch': arch, 'meta': m}
    del training; gc.collect()

    daily = {}  # recipe name -> seed -> np.array

    def evaluate(recipe):
        daily[recipe['name']] = {}
        for s, info in seeds.items():
            info['model'].load_state_dict(apply(info['original'], recipe, info['diag']), strict=True)
            _, rows_ = score(info['model'], validation)
            daily[recipe['name']][s] = np.array([r['RankIC'] for r in rows_])

    for i, recipe in enumerate(recipes):
        evaluate(recipe)
        if i % 20 == 0:
            print('EDIT', i+1, '/', len(recipes), flush=True); dump(out/'status.json', {'state': 'editing', 'evaluated': i+1})
    base = daily['original']
    stats = {r['name']: gain_stats(daily[r['name']], base) for r in recipes[1:]}
    random_bar = max(stats[r['name']]['mean_gain'] for r in recipes if r['family'] == 'random')
    structured = [r for r in recipes if r['family'] in FAMILIES]
    family_winners = []
    for fam in FAMILIES:
        ok = [r for r in structured if r['family'] == fam and passes(stats[r['name']], random_bar)]
        if ok:
            family_winners.append(max(ok, key=lambda r: stats[r['name']]['mean_gain']))
    combos = []
    for count in range(2, len(family_winners)+1):
        for subset in itertools.combinations(family_winners, count):
            recipe = {'name': 'combined_'+'_'.join(r['name'] for r in subset), 'family': 'combined',
                      'kind': 'combine', 'edits': list(subset)}
            evaluate(recipe); stats[recipe['name']] = gain_stats(daily[recipe['name']], base); combos.append(recipe)
    eligible = [r for r in family_winners+combos if passes(stats[r['name']], random_bar)]
    winner = max(eligible, key=lambda r: stats[r['name']]['mean_gain']) if eligible else recipes[0]
    dump(out/'edit_validation.json', [{'recipe': r, 'validation_gain': stats.get(r['name']),
                                       'eligible': r in eligible or (r in structured and passes(stats[r['name']], random_bar))}
                                      for r in recipes[1:]+combos])
    top_structured = sorted(structured, key=lambda r: -stats[r['name']]['mean_gain'])[:10]
    print('RANDOM BAR', random_bar, flush=True)
    for r in top_structured:
        print('TOP', r['name'], json.dumps(stats[r['name']]), passes(stats[r['name']], random_bar), flush=True)

    # ---- Freeze ----
    frozen = {}
    for s, info in seeds.items():
        state = apply(info['original'], winner, info['diag'])
        torch.save({'model_state_dict': state, 'config': info['cp']['config'], 'architecture': info['arch'],
                    'source_sha256': info['meta']['sha256'], 'manual_edit': winner, 'inference_only': True},
                   out/f'seed{s}/selected_edit.pt')
        frozen[s] = checksum(out/f'seed{s}/selected_edit.pt')
    selection = {'group': chosen, 'members': [info['meta'] for info in seeds.values()],
                 'winner': winner, 'winner_validation_gain': stats.get(winner['name']),
                 'random_control_bar': random_bar, 'n_structured': len(structured),
                 'n_eligible_family_winners': len(family_winners), 'combos': len(combos),
                 'selected_checkpoint_sha256': frozen, 'selection_used_test_metrics': False}
    dump(out/'selection.json', selection)
    print('FROZEN', json.dumps(selection, default=str), flush=True)

    # ---- Test (first access) ----
    test = DailyData(DATA/'csi300_dl_test.pkl', '2020-07-01', '2022-12-31')
    test_manifest = test.manifest; testing = cache(test); del test; gc.collect()
    per_seed = {}; diffs = []
    for s, info in seeds.items():
        res = {}
        for name in ['original', 'selected_edit']:
            if name == 'original':
                state = info['original']
            else:
                state = torch.load(out/f'seed{s}/selected_edit.pt', map_location='cpu', weights_only=False)['model_state_dict']
            info['model'].load_state_dict(state, strict=True)
            metrics, d = score(info['model'], testing); res[name] = {'metrics': metrics, 'daily': d}
            pd.DataFrame(d).to_csv(out/f'seed{s}/{name}_test_daily.csv', index=False)
            print('TEST seed', s, name, metrics, flush=True)
        per_seed[s] = {k: v['metrics'] for k, v in res.items()}
        diffs.append(np.array([r['RankIC'] for r in res['selected_edit']['daily']])
                     - np.array([r['RankIC'] for r in res['original']['daily']]))
        assert checksum(Path(info['meta']['path'])) == info['meta']['sha256']
    pooled = np.stack(diffs).mean(0); boot = block_bootstrap(pooled, 20, 5000)
    mean = {name: {k: float(np.mean([per_seed[s][name][k] for s in per_seed])) for k in ['IC', 'ICIR', 'RankIC', 'RankICIR']}
            for name in ['original', 'selected_edit']}
    result = {'protocol': protocol, 'selection': selection, 'validation_manifest': validation_manifest,
              'train_manifest': train_manifest, 'test_manifest': test_manifest,
              'test_per_seed': per_seed, 'test_seed_mean': mean,
              'paired_rankic': {'delta': float(pooled.mean()), 'ci95': np.quantile(boot, [.025, .975]).tolist(),
                                'seeds_improved': int(sum(d.mean() > 0 for d in diffs)), 'seeds': len(diffs)},
              'checks': {'source_unchanged': True, 'selection_frozen_before_test_access': True}}
    dump(out/'results.json', result); dump(out/'status.json', {'state': 'complete'})
    print('RESULT', json.dumps(result['paired_rankic']), json.dumps(mean), flush=True)


if __name__ == '__main__':
    main()
