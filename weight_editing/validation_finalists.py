"""Select five direct-weight-edit finalists on validation, then test a frozen list."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

from explore import ROOT, DailyData, apply, bootstrap, cache, checksum, diagnostics, dump, score
from validation_selected import instantiate, inventory

DATA = ROOT / 'milestone_work/data/opensource'
BASELINES = [ROOT / f'milestone_work/verified_reproduction/runs/controlled/width256-seed{s}/seed-{s}/threshold_selected.pt'
             for s in range(3)]


def recipes():
    result = [{'name': 'original', 'kind': 'identity', 'reason': 'Unedited control; wins exact ties.'}]
    for layer in (2, 3):
        for factor in (.8, 1.2):
            result.append(dict(name=f'qk_layer{layer}_{factor}', kind='qk', layer=layer,
                               head=-1, factor=factor,
                               reason='Scale attention logits by factor squared to soften/sharpen concentration.'))
    for factor in (.5, .8):
        result.append(dict(name=f'gate_{factor}', kind='gate_all', factor=factor,
                           reason='Shrink gate logits toward uniform feature multipliers.'))
    for label in ('temporal', 'stock'):
        for alpha in (.15, .3):
            result.append(dict(name=f'{label}_pc_{alpha}', kind='project', label=label,
                               mode='pc', alpha=alpha,
                               reason='Damp dominant date-centered training activation direction in FFN output.'))
        result.append(dict(name=f'{label}_neurons16_half', kind='neurons', label=label,
                           count=16, factor=.5,
                           reason='Damp 16 largest training RMS-times-output-norm neuron contributions.'))
    return result


def fingerprint(state, arch):
    h = hashlib.sha256(json.dumps(arch, sort_keys=True).encode())
    for k, v in sorted(state.items()):
        h.update(k.encode()); h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def select(out, smoke):
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        'created_unix': time.time(), 'smoke': smoke, 'gradient_updates': False,
        'parent_selection': 'Fresh common-validation RankIC evaluation; top five distinct run directories, best snapshot per run; numerical duplicates excluded.',
        'finalist_selection': 'Top five unique weight/architecture candidates globally across five parents and 13 recipes per parent, originals eligible; stable ties prefer originals then earlier parent/recipe. No diversity quota.',
        'validation': '2020-04-01 through 2020-06-19; five final trading dates purged; 54 dates',
        'training_diagnostics': 'Last 60 training dates after five-date purge; per-parent activation PCA and neuron contribution ranking.',
        'test': 'Separate invocation, only frozen five finalists, their parents, and fixed canonical dense width-256 seeds 0-2; 611 dates July 2020-December 2022.',
        'recipes': recipes(), 'baseline_paths': [str(p) for p in BASELINES],
        'limitations': ['Test dates and earlier research results already inspected historically; retrospective experiment, not fresh holdout.',
                       'Validation reused for historical snapshots, parent and edit selection; validation optimism/multiple comparisons.',
                       'Renewed upstream validation preprocessing caveat unresolved.',
                       'Mechanistic manually specified tensor-edit search; no demonstration of unique LLM reasoning benefit.',
                       'Five finalists may share a parent; they are not independent seeds. No portfolio backtest.'],
    }
    dump(out / 'protocol.json', protocol)
    src = out / 'source'; src.mkdir()
    paths = [Path(__file__), ROOT/'weight_editing/explore.py', ROOT/'weight_editing/validation_selected.py',
             ROOT/'temporal_attention/model.py', ROOT/'temporal_attention/train.py',
             ROOT/'top k/src/model.py', ROOT/'ranking loss/ranking_experiment/shared.py']
    hashes = {str(p.relative_to(ROOT)): checksum(p) for p in paths}
    for i, p in enumerate(paths): shutil.copy2(p, src / f'{i}_{p.name}')
    dump(out/'source_hashes.json', hashes)
    valid = DailyData(DATA/'csi300_dl_valid.pkl', '2020-04-01', '2020-06-30', purge=5, limit=3 if smoke else None)
    dump(out/'validation_manifest.json', valid.manifest)
    validation = cache(valid); del valid; gc.collect()
    rows, excluded, seen = [], [], {}
    for path in inventory():
        cp = torch.load(path, map_location='cpu', weights_only=False)
        config = cp.get('config', {})
        if (config.get('limit_dates') or config.get('max_dates') or
                config.get('universe', 'csi300') != 'csi300' or config.get('data_version', 'opensource') != 'opensource'):
            excluded.append({'path': str(path), 'reason': 'limited dates/incompatible data'}); continue
        try:
            model, state, arch = instantiate(path, cp)
        except (ValueError, KeyError, RuntimeError) as error:
            excluded.append({'path': str(path), 'reason': str(error)}); continue
        fp = fingerprint(state, arch)
        if fp in seen:
            excluded.append({'path': str(path), 'reason': 'duplicate', 'of': seen[fp]}); continue
        seen[fp] = str(path)
        metrics, daily = score(model, validation)
        rows.append(dict(path=str(path), sha256=checksum(path), architecture=arch,
                         epoch=cp.get('epoch'), validation=metrics, fingerprint=fp))
        dump(out/'checkpoint_validation.json', rows)
        print('PARENT', len(rows), path.relative_to(ROOT), metrics['RankIC'], flush=True)
        if smoke and len(rows) >= 2: break
    dump(out/'excluded.json', excluded)
    ranked = sorted(rows, key=lambda r: -r['validation']['RankIC'])
    parents, run_dirs = [], set()
    for row in ranked:
        run_dir = str(Path(row['path']).parent)
        if run_dir not in run_dirs:
            parents.append(row); run_dirs.add(run_dir)
        if len(parents) == 5: break
    assert len(parents) == (2 if smoke else 5)
    dump(out/'parents.json', parents)
    train = DailyData(DATA/'csi300_dl_train.pkl', '2008-01-01', '2020-03-31', purge=5)
    train.groups = train.groups[-(2 if smoke else 60):]
    manifest = train.manifest
    manifest['diagnostic_dates'] = [str(g[0].date()) for g in train.groups]
    dump(out/'training_manifest.json', manifest)
    training = cache(train); del train; gc.collect()
    edit_rows, unique = [], set()
    for i, parent in enumerate(parents):
        folder = out/f'parent{i}'; folder.mkdir()
        shutil.copy2(parent['path'], folder/'original.pt')
        cp = torch.load(folder/'original.pt', map_location='cpu', weights_only=False)
        model, original, arch = instantiate(Path(parent['path']), cp)
        diag = diagnostics(model, training); torch.save(diag, folder/'diagnostics.pt')
        for recipe in recipes():
            state = apply(original, recipe, diag)
            model.load_state_dict(state, strict=True)
            metrics, daily = score(model, validation)
            if recipe['kind'] == 'identity':
                assert abs(metrics['RankIC']-parent['validation']['RankIC']) < 1e-12
            fp = fingerprint(state, arch)
            row = dict(parent_index=i, parent=parent, recipe=recipe, validation=metrics,
                       validation_gain=metrics['RankIC']-parent['validation']['RankIC'],
                       fingerprint=fp, duplicate=fp in unique)
            unique.add(fp); edit_rows.append(row)
            pd.DataFrame(daily).to_csv(folder/f"{recipe['name']}_validation_daily.csv", index=False)
            print('EDIT', i, recipe['name'], metrics['RankIC'], flush=True)
        assert checksum(Path(parent['path'])) == parent['sha256']
        dump(out/'edit_validation.json', edit_rows)
    # Freeze the global list before the test process can open the test sampler.
    ranked_edits = sorted((r for r in edit_rows if not r['duplicate']),
                          key=lambda r: (-r['validation']['RankIC'], r['recipe']['kind'] != 'identity', r['parent_index']))
    finalists = ranked_edits[:5]
    assert len(finalists) == 5
    for i, row in enumerate(finalists):
        folder = out/f"parent{row['parent_index']}"
        cp = torch.load(folder/'original.pt', map_location='cpu', weights_only=False)
        _, original, arch = instantiate(Path(row['parent']['path']), cp)
        diag = torch.load(folder/'diagnostics.pt', map_location='cpu', weights_only=False)
        state = apply(original, row['recipe'], diag)
        path = out/f'finalist{i+1}.pt'
        torch.save(dict(model_state_dict=state, config=cp['config'], architecture=arch, seed=arch['seed'],
                        manual_edit=row['recipe'], inference_only=True), path)
        reloaded = torch.load(path, map_location='cpu', weights_only=False)['model_state_dict']
        assert fingerprint(reloaded, arch) == row['fingerprint']
        saved = torch.load(path, map_location='cpu', weights_only=False)
        _, saved_state, saved_arch = instantiate(Path(row['parent']['path']), saved)
        assert fingerprint(saved_state, saved_arch) == row['fingerprint']
        row['checkpoint'] = str(path.resolve()); row['checkpoint_sha256'] = checksum(path)
    selection = dict(finalists=finalists, n_snapshots=len(rows), n_parents=len(parents),
                     n_candidates=len(edit_rows), protocol_sha256=checksum(out/'protocol.json'),
                     baseline_sha256={str(p): checksum(p) for p in BASELINES},
                     source_hashes=hashes, selection_used_test=False, frozen_unix=time.time())
    dump(out/'selection.json', selection)
    dump(out/'status.json', {'state': 'selection_frozen', 'smoke': smoke})
    print('FROZEN', [(r['parent_index'], r['recipe']['name'], r['validation']['RankIC']) for r in finalists], flush=True)


def test(out):
    assert not (out/'test_started.json').exists(), 'Test already started; do not rerun/adapt selection.'
    selection = json.loads((out/'selection.json').read_text())
    protocol = json.loads((out/'protocol.json').read_text())
    assert not protocol['smoke'], 'Smoke selection must never access test.'
    assert checksum(out/'protocol.json') == selection['protocol_sha256']
    for rel, digest in selection['source_hashes'].items(): assert checksum(ROOT/rel) == digest
    for row in selection['finalists']:
        assert checksum(Path(row['checkpoint'])) == row['checkpoint_sha256']
        assert checksum(Path(row['parent']['path'])) == row['parent']['sha256']
    for path, digest in selection['baseline_sha256'].items(): assert checksum(Path(path)) == digest
    frozen_hash = checksum(out/'selection.json')
    dump(out/'test_started.json', {'selection_sha256': frozen_hash, 'started_unix': time.time()})
    data = DailyData(DATA/'csi300_dl_test.pkl', '2020-07-01', '2022-12-31')
    dump(out/'test_manifest.json', data.manifest)
    testing = cache(data); del data; gc.collect()
    evaluated = {}

    def evaluate(name, path, source_path=None, expected_fp=None):
        cp = torch.load(path, map_location='cpu', weights_only=False)
        model, state, arch = instantiate(source_path or path, cp)
        fp = fingerprint(state, arch)
        if expected_fp is not None: assert fp == expected_fp
        if fp not in evaluated:
            metrics, daily = score(model, testing)
            evaluated[fp] = (metrics, daily)
        metrics, daily = evaluated[fp]
        pd.DataFrame(daily).to_csv(out/f'{name}_test_daily.csv', index=False)
        print('TEST', name, metrics['RankIC'], flush=True)
        return metrics, daily

    baseline = [evaluate(f'dense_seed{s}', p) for s, p in enumerate(BASELINES)]
    base_daily = [{'date': ds[0]['date'], 'RankIC': float(np.mean([d['RankIC'] for d in ds]))}
                  for ds in zip(*(d for _, d in baseline))]
    baseline_mean = float(np.mean([m['RankIC'] for m, _ in baseline]))
    results = []
    for i, row in enumerate(selection['finalists']):
        parent = row['parent']; pi = row['parent_index']
        pm, pdaily = evaluate(f'parent{pi}', out/f'parent{pi}/original.pt', Path(parent['path']), parent['fingerprint'])
        fm, fdaily = evaluate(f'finalist{i+1}', Path(row['checkpoint']), Path(parent['path']), row['fingerprint'])
        assert [d['date'] for d in fdaily] == [d['date'] for d in base_daily] == [d['date'] for d in pdaily]
        results.append(dict(validation_rank=i+1, parent_index=pi, parent_path=parent['path'],
                            recipe=row['recipe'], validation=row['validation'], parent_validation=parent['validation'],
                            test=fm, parent_test=pm, versus_parent=bootstrap(pdaily, fdaily),
                            versus_dense_mean=bootstrap(base_daily, fdaily)))
        dump(out/'test_progress.json', results)
    assert checksum(out/'selection.json') == frozen_hash
    for row in selection['finalists']: assert checksum(Path(row['parent']['path'])) == row['parent']['sha256']
    result = dict(selection_sha256=frozen_hash, finalists=results,
                  dense_baseline_per_seed=[m for m, _ in baseline], dense_baseline_mean_RankIC=baseline_mean,
                  checks=dict(source_unchanged=True, frozen_selection_unchanged=True, reload_verified=True,
                              selection_before_test_access=True),
                  uncertainty='Paired circular date-block bootstrap, block=20, replicates=3000, seed=0; conditional on selection; no multiple-testing adjustment.')
    dump(out/'results.json', result)
    dump(out/'status.json', {'state': 'complete'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['select', 'test'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4); torch.manual_seed(0)
    if args.stage == 'select': select(args.output, args.smoke)
    else:
        assert not args.smoke
        test(args.output)


if __name__ == '__main__': main()
