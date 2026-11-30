"""Sequential width-256 CSI300 ranking/random controls with durable progress."""
import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, default=ROOT/'milestone_work/data/opensource')
    p.add_argument('--random-k', type=int, nargs='+', default=[100])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if any(k < 1 for k in a.random_k): p.error('k must be positive')
    output = a.output.resolve()
    jobs = [('ranking', seed, None) for seed in range(5)]
    jobs += [('random', seed, k) for k in dict.fromkeys(a.random_k) for seed in range(5)]
    commands = []
    for method, seed, k in jobs:
        name = f'{method}_seed{seed}' if k is None else f'random_k{k}_seed{seed}'
        cwd = ROOT/('ranking loss' if method == 'ranking' else 'top k')
        command = [sys.executable, '-u', '-m', 'ranking_experiment.train' if method == 'ranking' else 'src.train',
                   '--width', '256', '--seed', str(seed), '--epochs', '40', '--device', 'cpu',
                   '--data-dir', str(a.data_dir.resolve()), '--output', str(output/name)]
        command += ['--ranking-weight', '0.1'] if method == 'ranking' else ['--mode', 'random', '--k', str(k), '--neighbor-seed', str(seed)]
        command += ['--limit-dates', '5', '--epochs', '1'] if a.smoke else ['--evaluate-test']
        commands.append(dict(name=name, cwd=str(cwd), command=command))
    if a.dry_run:
        print(json.dumps(commands, indent=2)); return
    output.mkdir(parents=True, exist_ok=True)
    plan = {'smoke': a.smoke, 'jobs': commands}
    plan_path = output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        p.error('Existing output has a different plan')
    plan_path.write_text(json.dumps(plan, indent=2))
    snapshot = output/'source'
    if not snapshot.exists():
        snapshot.mkdir()
        shutil.copy2(__file__, snapshot)
        shutil.copytree(ROOT/'top k/src', snapshot/'src', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(ROOT/'ranking loss/ranking_experiment', snapshot/'ranking_experiment', ignore=shutil.ignore_patterns('__pycache__'))
    rows = []
    for job in commands:
        result_path = output/job['name']/'results.json'
        if not result_path.exists():
            (output/'status.json').write_text(json.dumps({'state':'running', 'job':job['name']}))
            with (output/(job['name']+'.log')).open('a') as log:
                run = subprocess.run(job['command'], cwd=job['cwd'], stdout=log, stderr=subprocess.STDOUT)
            if run.returncode:
                (output/'status.json').write_text(json.dumps({'state':'failed', 'job':job['name'], 'returncode':run.returncode}))
                raise SystemExit(run.returncode)
        result = json.loads(result_path.read_text())
        rows.append({'run':job['name'], 'epochs':result['epochs'], **result.get('test', result['validation'])})
        with (output/'metrics.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for row in rows:
        group = row['run'].rsplit('_seed', 1)[0]
        summary.setdefault(group, []).append(row)
    aggregates = {}
    for group, records in summary.items():
        aggregates[group] = {'seeds':len(records)}
        for metric in ['IC', 'RankIC', 'ICIR', 'RankICIR']:
            values = [r[metric] for r in records if r.get(metric) is not None]
            aggregates[group][metric] = {'mean':statistics.mean(values) if values else None,
                                         'sample_std':statistics.stdev(values) if len(values)>1 else None}
    (output/'summary.json').write_text(json.dumps(aggregates, indent=2))
    (output/'status.json').write_text(json.dumps({'state':'complete', 'runs':len(rows), 'smoke':a.smoke}))


if __name__ == '__main__': main()
