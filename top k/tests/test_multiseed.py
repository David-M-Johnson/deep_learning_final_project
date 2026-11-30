import json
import pytest
from pathlib import Path
from src.multiseed import build_jobs


def test_paired_schedule_has_all_six_runs_with_identical_protocol(tmp_path):
    config=json.loads((Path(__file__).resolve().parents[1]/'configs/csi300_seeds1_2.json').read_text())
    jobs=build_jobs(config,tmp_path)
    assert len(jobs)==6
    assert len({j['name'] for j in jobs})==6
    assert [(j['settings']['seed'],j['settings']['mode'],j['settings']['k']) for j in jobs]==[
        (1,'dense',300),(1,'topk',100),(1,'topk',150),
        (2,'dense',300),(2,'topk',100),(2,'topk',150)]
    for job in jobs:
        cmd=job['command']
        assert cmd[cmd.index('--width')+1]=='256'
        assert cmd[cmd.index('--epochs')+1]=='40'
        assert cmd[cmd.index('--stop-loss')+1]=='0.95'
        assert '--evaluate-test' in cmd


def test_smoke_schedule_excludes_test_and_bounds_work(tmp_path):
    cfg={'width':256,'epochs':40,'device':'cpu','stop_loss':.95,
         'runs':[{'mode':'topk','k':150,'seed':1}]}
    job=build_jobs(cfg,tmp_path,smoke=True)[0]
    cmd=job['command']
    assert '--evaluate-test' not in cmd
    assert cmd[cmd.index('--limit-dates')+1]=='2'
    assert cmd[cmd.index('--epochs')+1]=='1'


@pytest.mark.parametrize("seed", [3, 4])
def test_additional_seed_matches_existing_protocol_and_has_three_paired_jobs(tmp_path, seed):
    folder=Path(__file__).resolve().parents[1]/'configs'
    existing=json.loads((folder/'csi300_seeds1_2.json').read_text())
    config=json.loads((folder/f'csi300_seed{seed}.json').read_text())
    assert {k:v for k,v in config.items() if k!='runs'}=={k:v for k,v in existing.items() if k!='runs'}
    jobs=build_jobs(config,tmp_path)
    assert [j['name'] for j in jobs]==[f'csi300_dense_seed{seed}',f'csi300_top100_seed{seed}',f'csi300_top150_seed{seed}']
    assert all(j['settings']['seed']==seed for j in jobs)
