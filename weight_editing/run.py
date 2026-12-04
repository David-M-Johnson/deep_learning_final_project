"""Bounded, validation-selected direct parameter edits; no gradient training."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from temporal_attention.train import MASTER, DailyData, evaluate, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'runs/temporal_recency_seeds/temporal_seed2/selected.pt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'milestone_work/data/opensource')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output
    shutil.copy2(args.source, out/'original.pt')
    source_hash = checksum(args.source)
    checkpoint = torch.load(out/'original.pt', map_location='cpu', weights_only=False)
    config = checkpoint['config']
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = MASTER(158, config['width'], 4, 2, .5, .5, 158, 221, 5, 'dense', 10)
    original = checkpoint['model_state_dict']
    model.load_state_dict(original, strict=True)
    model.eval()
    # Every candidate is an independent edit of the original parameter tensors.
    edits = []
    def add(name, keys, factor):
        edits.append({'name': name, 'keys': keys, 'factor': factor})
    gate = ['feature_gate.trans.weight', 'feature_gate.trans.bias']
    for factor in [.5, .8, 1.2]:
        add(f'gate_logits_{factor}', gate, factor)
    for layer, label in [(2, 'temporal'), (3, 'stock')]:
        for factor in [.8, 1.2]:
            add(f'{label}_qk_{factor}', [f'layers.{layer}.qtrans.weight', f'layers.{layer}.ktrans.weight'], factor)
    for factor in [.8, 1.2]:
        add(f'pool_logits_{factor}', ['layers.4.trans.weight'], factor)
    for factor in [0., .5]:
        add(f'gate_bias_{factor}', ['feature_gate.trans.bias'], factor)
    add('input_bias_half', ['layers.0.bias'], .5)
    for layer, label in [(2, 'temporal'), (3, 'stock')]:
        for factor in [.8, 1.2]:
            add(f'{label}_ffn_output_{factor}', [f'layers.{layer}.ffn.3.weight', f'layers.{layer}.ffn.3.bias'], factor)
    add('decoder_bias_zero', ['layers.5.bias'], 0.)
    add('positive_output_scale_control', ['layers.5.weight', 'layers.5.bias'], .5)
    for edit in edits:
        assert all(k in original for k in edit['keys'])
    protocol = {'source': str(args.source.resolve()), 'source_sha256': source_hash,
                'selection': 'highest validation RankIC; baseline eligible; first wins ties',
                'edits': edits, 'seed': 0, 'training': False,
                'limitations': ['Source chosen using previously inspected test RankIC.',
                               'Validation has an unresolved upstream preprocessing caveat.',
                               'Only original and validation-selected copy are test-evaluated; no test-driven refinement.',
                               'Single checkpoint experiment; no claim of generalization.']}
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2))
    source = out/'source'
    source.mkdir()
    shutil.copy2(__file__, source/'run.py')
    shutil.copytree(ROOT/'temporal_attention', source/'temporal_attention', ignore=shutil.ignore_patterns('__pycache__'))
    valid = DailyData(args.data_dir/'csi300_dl_valid.pkl', '2020-04-01', '2020-06-30', purge=5)
    validation_manifest = valid.manifest
    rows = []
    best = None
    best_state = None
    for edit in [{'name': 'original', 'keys': [], 'factor': 1.}] + edits:
        state = {k: v.clone() for k, v in original.items()}
        for key in edit['keys']:
            state[key].mul_(edit['factor'])
        for key in original:
            if key not in edit['keys']:
                assert torch.equal(state[key], original[key])
        model.load_state_dict(state, strict=True)
        start = time.perf_counter()
        metrics = evaluate(model, valid, torch.device('cpu'))
        row = {'edit': edit, 'validation': metrics, 'seconds': time.perf_counter()-start}
        rows.append(row)
        if best is None or metrics['RankIC'] > best['validation']['RankIC']:
            best, best_state = row, state
        (out/'validation_results.json').write_text(json.dumps(rows, indent=2))
        (out/'status.json').write_text(json.dumps({'state':'validation', 'evaluated':len(rows), 'total':len(edits)+1}))
        print(edit['name'], metrics, flush=True)
    # Save inference-only metadata: optimizer state from the parent is not valid for edited weights.
    edited = {'model_state_dict': best_state, 'config': copy.deepcopy(config),
              'source_sha256': source_hash, 'manual_edit': best['edit'], 'inference_only': True}
    torch.save(edited, out/'selected_edit.pt')
    reloaded = torch.load(out/'selected_edit.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(reloaded['model_state_dict'], strict=True)
    x, _ = valid.batch(valid.groups[0])
    with torch.no_grad():
        loaded_prediction = model(x)
        model.load_state_dict(best_state, strict=True)
        assert torch.equal(loaded_prediction, model(x))
    control = next(r for r in rows if r['edit']['name']=='positive_output_scale_control')
    assert abs(control['validation']['RankIC']-rows[0]['validation']['RankIC']) < 1e-5
    del valid
    (out/'status.json').write_text(json.dumps({'state':'test', 'selected':best['edit']}))
    test = DailyData(args.data_dir/'csi300_dl_test.pkl', '2020-07-01', '2022-12-31')
    test_results = {}
    for name, state in [('original',original), ('selected_edit',best_state)]:
        model.load_state_dict(state, strict=True)
        folder = out/name
        folder.mkdir(exist_ok=True)
        test_results[name] = evaluate(model, test, torch.device('cpu'), folder/'test_predictions.csv')
        print('TEST', name, test_results[name], flush=True)
    assert checksum(args.source) == source_hash
    original_daily = pd.read_csv(out/'original/daily_metrics.csv')
    edited_daily = pd.read_csv(out/'selected_edit/daily_metrics.csv')
    assert original_daily.date.equals(edited_daily.date)
    differences = edited_daily.RankIC.to_numpy()-original_daily.RankIC.to_numpy()
    assert np.isfinite(differences).all()
    rng = np.random.default_rng(0)
    n, block_length = len(differences), 20
    means = []
    for _ in range(5000):
        starts = rng.integers(0, n, size=(n+block_length-1)//block_length)
        indices = ((starts[:, None]+np.arange(block_length)) % n).ravel()[:n]
        means.append(float(differences[indices].mean()))
    uncertainty = {
        'method':'paired circular moving-block bootstrap of daily differences',
        'seed':0, 'replicates':5000, 'block_length_dates':block_length,
        'mean_delta':float(differences.mean()),
        'percentile_95_interval':np.quantile(means, [.025,.975]).tolist(),
        'scope':'conditional on selected checkpoint/edit and observed period; does not correct selection bias or measure seed variation'}
    result = {'protocol':protocol, 'validation_manifest':validation_manifest,
              'test_manifest':test.manifest, 'selected':best,
              'baseline_validation':rows[0]['validation'], 'test':test_results,
              'paired_rankic_uncertainty':uncertainty,
              'checks':{'source_unchanged':True, 'untargeted_tensors_unchanged':True,
                        'save_reload_predictions_equal':True, 'positive_scale_control_passed':True}}
    (out/'results.json').write_text(json.dumps(result, indent=2))
    (out/'status.json').write_text(json.dumps({'state':'complete'}))


if __name__ == '__main__':
    main()
