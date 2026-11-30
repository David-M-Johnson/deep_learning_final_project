"""Sequential paired dense/top-100/top-150 runs from a configuration."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def build_jobs(config, output, smoke=False):
    jobs = []
    seen = set()
    for entry in config['runs']:
        name = f"csi300_{'dense' if entry['mode']=='dense' else 'top'+str(entry['k'])}_seed{entry['seed']}"
        if name in seen:
            raise ValueError('Duplicate job name')
        seen.add(name)
        command = [sys.executable, '-u', '-m', 'src.train', '--output', str(output/name),
                   '--mode', entry['mode'], '--k', str(entry['k']), '--seed', str(entry['seed']),
                   '--width', str(64 if smoke else config['width']),
                   '--epochs', str(1 if smoke else config['epochs']),
                   '--device', config['device'], '--stop-loss', str(config['stop_loss'])]
        command += ['--limit-dates', '2'] if smoke else ['--evaluate-test']
        jobs.append({'name': name, 'settings': entry, 'command': command, 'status': 'queued'})
    return jobs


def write_state(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/csi300_seeds1_2.json')
    p.add_argument('--output', type=Path, default=ROOT/'runs/paired_seeds1_2')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    output = args.output.resolve()
    config = json.loads(args.config.read_text())
    jobs = build_jobs(config, output, args.smoke)
    if args.dry_run:
        print(json.dumps(jobs, indent=2)); return
    # Exclusive directory creation prevents duplicate queues and overwrites.
    output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'running', 'suite_pid': os.getpid(), 'smoke': args.smoke,
             'config': config, 'started_unix': time.time(), 'runs': jobs}
    state_path = output/'suite_status.json'
    write_state(state_path, state)
    shutil.copytree(ROOT/'src', output/'source'/'src', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(args.config, output/'source'/'suite_config.json')
    for file in ['requirements.txt','requirements-data.txt','environment-macos.txt']:
        shutil.copy2(ROOT/file, output/'source'/file)
    results = []
    for job in jobs:
        job['status'] = 'running'
        job['started_unix'] = time.time()
        write_state(state_path, state)
        print('START '+job['name'], flush=True)
        try:
            with (output/(job['name']+'.log')).open('x') as log:
                child = subprocess.Popen(job['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                job['pid'] = child.pid
                write_state(state_path, state)
                code = child.wait()
            job['exit_code'] = code
            if code:
                raise RuntimeError(f"{job['name']} exited with {code}")
            result = json.loads((output/job['name']/'results.json').read_text())
            if not args.smoke and (result.get('smoke_only') or 'test' not in result):
                raise RuntimeError('Incomplete full training/test result')
        except Exception as error:
            job['status'] = 'failed';job['error'] = str(error)
            state['status'] = 'failed';write_state(state_path, state)
            raise
        job['status'] = 'complete';job['results'] = result
        job['finished_unix'] = time.time()
        write_state(state_path, state)
        record = {'model':job['name'], 'seed':job['settings']['seed'],
                  'epochs':result['epochs'], 'seconds':result['training_and_validation_seconds']}
        for split in ['validation','test']:
            if split in result:
                record.update({split+'_'+m:result[split][m] for m in ['IC','RankIC','ICIR','RankICIR']})
        results.append(record)
        with (output/'comparison.csv').open('w', newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(results)
        print('COMPLETE '+job['name'], flush=True)
    state['status']='complete';state['finished_unix']=time.time()
    write_state(state_path,state)
    print(f'ALL {len(jobs)} RUNS COMPLETE',flush=True)


if __name__ == '__main__':
    main()
