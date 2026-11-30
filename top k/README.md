# Top-k inter-stock attention experiments

Candidate modification of MASTER: preserve only the k highest-scoring source stocks
per target, head and time position. Dense mode is retained in the same implementation.
Self is eligible but not forced; k includes self if selected. Dense score computation
is still performed, so no computational efficiency gain is claimed.

## Completed results through seed 3

Dense, top-100 and top-150 have **four completed seeds (0--3)**. Top-10 and top-50
have seed 0 only. Width is 256 throughout; test covers the same 611 dates,
July 1, 2020--December 30, 2022. **Seed 4 is currently running and is excluded.**

| Model | Seeds | Mean IC ± SD | Mean RankIC ± SD | Mean ICIR ± SD | Mean RankICIR ± SD |
| --- | --- | ---: | ---: | ---: | ---: |
| dense | 0--3 | 0.05842 ± 0.00537 | 0.06676 ± 0.00441 | 0.40208 ± 0.06290 | 0.44842 ± 0.05413 |
| top100 | 0--3 | 0.05724 ± 0.00293 | 0.06438 ± 0.00359 | 0.37912 ± 0.02740 | 0.41805 ± 0.04615 |
| top150 | 0--3 | 0.05808 ± 0.00430 | 0.06436 ± 0.00369 | 0.37851 ± 0.02954 | 0.40815 ± 0.03651 |

SD is sample standard deviation across seeds, not uncertainty across test dates.
See [results.csv](results.csv) for every completed run, [summary.csv](summary.csv)
for aggregate values, [epoch_metrics.csv](epoch_metrics.csv) for training/diagnostic
validation histories, and [results_provenance.json](results_provenance.json) for
source-run locations, data checksums and prediction-date ranges.

**Conclusion:** the seed-0 gains did not persist consistently. Dense has the higher
four-seed mean IC and RankIC than either top-k variant. Neither top-100 nor top-150
has demonstrated an overall forecasting improvement. Seeds 0/1 favored the top-k
variants on IC/RankIC, while seeds 2/3 favored dense; all valid runs are included.
These repeated seeds measure initialization sensitivity but do not remove the
exploratory test reuse involved in selecting larger k after earlier results.
Random-neighbor controls and statistical uncertainty analysis remain outstanding.

The dense seed-0 row is the ranking-loss experiment's MSE-only control; subsequent
dense runs use the same dense architecture and data/metrics pipeline via `src/train.py`.
All configurations use eight-day inputs, 158 stock and 63 market features, width 256,
four temporal/two stock heads, dropout .5, beta 5, Adam 1e-5 and the same purged date
boundaries. Checkpoint selection is first mean training MSE<=.95, otherwise epoch 40.
Validation is diagnostic due to the documented upstream processing caveat.

Run durations vary with stopping epoch and machine conditions; they are not fixed-work
speed comparisons. Dense scores are computed before top-k masking, so no computational
savings are claimed. No portfolio backtest has been run.

The release linked below includes full selected **seed-0** checkpoints for top-10,
top-50, top-100, ranking loss and its dense control. Later checkpoints and all per-stock
predictions remain local in ignored run folders. Raw datasets are not committed.

## Completed top-100 run and reproduction

Top-100 completed at epoch 25, with training MSE 0.949452 and approximately
70.8 minutes of training/validation. Its settings match top-10/top-50, including
the data snapshot, split exclusions and MSE threshold. Test evaluation used the
same 611 dates. Larger k is not assumed to improve performance monotonically.

Recorded settings are in [configs/csi300_top100_seed0.json](configs/csi300_top100_seed0.json).
From the repository root, inspect or launch a new run:

```bash
.venv/bin/python "top k/run_config.py" --dry-run
.venv/bin/python "top k/run_config.py" --output runs/new_top100_seed0
```

The launcher uses the `top k/` working directory and the current Python environment.
Choose a fresh output directory; completed outputs are never overwritten.
The equivalent direct command from `top k/` is:

```bash
../.venv/bin/python -u -m src.train --output runs/new_top100_seed0 --mode topk --k 100 --width 256 --epochs 40 --seed 0 --device cpu --evaluate-test
```

No new model implementation was needed: the existing positive-integer k setting
supports 100. A 120-stock mask/gradient check and real-data smoke run passed.
Top-k attention is an established technique, e.g. Gupta et al. (2021),
[Memory-efficient Transformers via Top-k Attention](https://aclanthology.org/2021.sustainlp-1.5/).
Our implementation does not adopt that paper's memory-optimized chunking method.
MASTER's main paper includes an LSH clustering comparison; neither its main paper
nor supplied supplement reports an explicit top-k stock-attention experiment.
This observation does not establish that the original authors never considered it.

## Top-150 follow-up

A top-150 width-256 seed-0 run uses the same data, preprocessing, date boundaries,
optimizer and MSE<=0.95/40-epoch stopping protocol. It is exploratory follow-up
to previously inspected top-k test results; no improvement is assumed.
The configuration is `configs/csi300_top150_seed0.json`.

```bash
# From repository root; output directory must be new:
.venv/bin/python "top k/run_config.py" --config "top k/configs/csi300_top150_seed0.json" --dry-run
caffeinate -i .venv/bin/python "top k/run_config.py" --config "top k/configs/csi300_top150_seed0.json"
```

Run artifacts are written to ignored `top k/runs/csi300_top150_seed0/` with log
`top k/runs/csi300_top150_seed0.log`. Results will be reported after completion.

## Paired seeds 1 and 2

The frozen six-run schedule in `configs/csi300_seeds1_2.json` is:

1. Dense seed 1, top-100 seed 1, top-150 seed 1.
2. Dense seed 2, top-100 seed 2, top-150 seed 2.

Every run uses width 256, the same open-source CSI300 files and boundary purges,
Adam 1e-5, dropout .5, beta 5, four CPU threads and the MSE<=.95/40-epoch rule.
Each run is initialized from scratch, not a seed-0 checkpoint. Test is evaluated
once at the predetermined selected checkpoint; no configuration changes depend
on intermediate test results. This measures initialization sensitivity but does
not undo the prior exploratory selection of k using the same test period.

From `top k/`:

```bash
# Inspect without launching:
../.venv/bin/python -m src.multiseed --dry-run
# New output directory required; six runs execute sequentially:
caffeinate -i ../.venv/bin/python -u -m src.multiseed --output runs/paired_seeds1_2
```

The suite writes `suite_status.json`, per-run logs/checkpoints/results and a growing
`comparison.csv` under ignored `runs/paired_seeds1_2/`. It snapshots source and
configuration before training and stops the queue if a child fails. It does not
resume failed/interrupted training automatically. `caffeinate` covers the entire
queue and children; keep the laptop plugged in with the lid open. No automatic
completion notification is configured. Initial runtime allowance: 7--10 hours,
based on seed-0 runs; stopping epochs vary by seed.

## Paired seed 3

`configs/csi300_seed3.json` runs dense, top-100 and top-150 sequentially, all seed 3,
with the same data and training settings as the seeds 1/2 suite. No seed-0 weights
are reused. This is a fourth seed per model; seed 4 is not included.

```bash
# From top k/; output directory must be new:
caffeinate -i ../.venv/bin/python -u -m src.multiseed --config configs/csi300_seed3.json --output runs/paired_seed3
```

Logs, status, per-run checkpoints and test metrics go in ignored `runs/paired_seed3/`.
The overall log is `runs/paired_seed3.log`. Allow roughly 3.5--4 hours based on prior
runs, with possible overruns if a seed needs more epochs. The process does not stop
at a wall-clock deadline. Keep the Mac plugged in and lid open; caffeinate covers
the full queue. Failures stop subsequent jobs. No automatic completion notification
or checkpoint-resume command is implemented.

## Paired seed 4

`configs/csi300_seed4.json` queues dense, top-100 and top-150 for seed 4, using
identical data and training settings to seeds 0--3. This completes five seeds per
model when all runs finish. Existing runs are preserved and no checkpoint is reused.

```bash
# From top k/, with a fresh output directory:
caffeinate -i ../.venv/bin/python -u -m src.multiseed --config configs/csi300_seed4.json --output runs/paired_seed4
```

Status, logs, results and checkpoints are in ignored `runs/paired_seed4/`;
the overall log is `runs/paired_seed4.log`. Expected duration is roughly 3.5--4
hours based on seed 3, with possible overruns from different stopping epochs.

## Trained checkpoints on GitHub

Download the [CSI300 seed-0 checkpoint release](https://github.com/David-M-Johnson/deep_learning_final_project/releases/tag/csi300-seed0-checkpoints-v1). It includes the original
full selected checkpoint for top-10, top-50, top-100, ranking-loss dense MASTER
and its dense MSE control. Each `*-training.pt` file is about 9 MB and contains
model weights, optimizer state, epoch, configuration, RNG state and data manifest.
`training-manifest.json` records file sizes and SHA256 checksums. No datasets are
included, and release files are not downloaded automatically by `git pull`.

Keep the project code and use the matching feature ordering/preprocessing. These
trusted project checkpoints include historical Python metadata, so load them using
`torch.load(path, map_location="cpu", weights_only=False)`. The model weights are
under `model_state_dict`, and training settings are under `config`. Load those
weights into the corresponding MASTER architecture and call `model.eval()` for
prediction. Historical local paths in metadata do not need to match your machine.
The runner does not yet implement an automatic training-resume command.


## Commands

Fresh setup (Python 3.11, macOS/Linux):

```bash
git clone --recurse-submodules https://github.com/David-M-Johnson/deep_learning_final_project.git
cd deep_learning_final_project
python3.11 -m venv .venv
.venv/bin/python -m pip install -r "top k/requirements.txt"
cd "top k"
../.venv/bin/python -m pytest -q
```

For an existing clone, run `git pull` and `git submodule update --init original_paper/MASTER`
from the repository root before running tests. The reference checkout is pinned
by the parent repository. No training data is needed for the 18 correctness tests;
they use generated inputs plus the authors' supplied checkpoint.

On Windows, create the environment with `py -3.11 -m venv .venv` and use
`.venv\Scripts\python.exe` from the root or `..\.venv\Scripts\python.exe`
from this folder. Tests run on CPU; NVIDIA training requires a compatible CUDA
PyTorch installation. Windows/CUDA execution has not been verified here.

A new top-10 run (choose a new output directory):

```bash
../.venv/bin/python -m src.train --mode topk --k 10 --output runs/new_top10_seed0 --evaluate-test
```

Change `--k 50` for top-50, `--k 100` for top-100, or `--mode dense` for a matched dense run.
Full training additionally requires the authors' CSI300 open-source pickles:
`csi300_dl_train.pkl`, `csi300_dl_valid.pkl`, `csi300_dl_test.pkl`.
Obtain them from the [upstream dataset links](https://github.com/SJTU-DMTai/MASTER#dataset)
and place them in the shared repository-root `data/opensource/` directory.
Default data paths point there; use `--data-dir` for a different location.
Final selected checkpoints are available in the linked GitHub Release; prediction files remain local;
`results.csv` contains their summary. See the protocol for exact split/filtering choices.
Install dependencies with `../.venv/bin/python -m pip install -r requirements-data.txt`.
The original checkout stays at `../original_paper/MASTER/` and was not changed.

## File inventory

| Path | Purpose |
| --- | --- |
| `run_config.py` | Launcher for named training settings, with dry-run and output override. |
| `configs/csi300_top150_seed0.json` | Top-150 width-256 seed-0 follow-up settings. |
| `configs/csi300_top100_seed0.json` | Reusable top-100 width-256 seed-0 training configuration. |
| `src/__init__.py` | Python package marker. |
| `src/model.py` | Attributed dense and top-k MASTER implementation. |
| `src/train.py` | Training, diagnostic validation, threshold/last checkpoints and optional test scoring. |
| `src/benchmark.py` | Bounded synthetic or trusted real-training-pickle throughput measurement. |
| `src/multiseed.py` | Sequential paired seeds 1/2 suite, failure handling, source snapshots and result aggregation. |
| `configs/csi300_seed4.json` | Three-run paired dense/top-100/top-150 seed-4 schedule. |
| `configs/csi300_seed3.json` | Three-run paired dense/top-100/top-150 seed-3 schedule. |
| `configs/csi300_seeds1_2.json` | Frozen six-run dense/top-100/top-150 schedule. |
| `tests/test_multiseed.py` | Matched schedule and bounded smoke/test-exclusion checks. |
| `src/queue_run.py` | Local sequential top-50 launcher after successful top-10 completion. |
| `tests/test_attention.py` | Dense/reference equivalence, neighbor counts, gradient/update/reload and checkpoint checks. |
| `tests/test_training.py` | Training label processing and inference-stock preservation checks. |
| `pytest.ini` | Local import path and test discovery configuration. |
| `requirements.txt` | Core dependency ranges. |
| `requirements-data.txt` | Additional Qlib dataset dependency. |
| `environment-macos.txt` | Installed Mac environment snapshot; not a CUDA lock. |
| `THIRD_PARTY_MASTER_LICENSE` | Upstream MIT license, SJTU-DMTai/MASTER revision de8f58557096abde4216a701b35fc4368158d111. |
| `docs/attention_benchmarks.md` | Semantics and measured synthetic/real throughput. |
| `docs/csi300_training.md` | Data audit, training protocol, limitations and completed-run notes. |
| `summary.csv` | Four-seed means and sample standard deviations for dense/top-100/top-150. |
| `epoch_metrics.csv` | Completed-run training and diagnostic-validation histories through seed 3. |
| `results_provenance.json` | Completed-run data checksums, date intervals and source locations, excluding local absolute paths. |
| `results.csv` | Small, committed-format Every completed local dense/top-k result through seed 3; seed 4 excluded. |
| `runs/` (ignored) | Full checkpoints, predictions, logs, manifests and source snapshots. |

Historical manifests and copied run source preserve their original commands/paths.
A directory move does not change the measured runs or their archived implementations.

## Random-neighbor control

`src/model.py` also supports `attention_mode="random"`; `src/train.py` exposes
`--mode random --neighbor-seed SEED`. Width and training settings are unchanged.
`tests/test_random.py` checks neighbor counts, RNG isolation, reproducibility,
evaluation determinism, dense equivalence at k>=N and finite gradients.
See the root README and `run_five_seed_controls.py` for the five-seed campaign,
mask resampling policy, generated artifact inventory and commands.
