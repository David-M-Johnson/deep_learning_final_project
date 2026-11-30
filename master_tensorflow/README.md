# Dense MASTER in TensorFlow

A readable proof-of-concept port of `milestone_work/verified_reproduction`.
Only this directory is changed. Training uses TensorFlow/Keras; PyTorch is used
only by the numerical comparison. No sparse attention or ranking extensions.

## Architecture

Input `[stocks, 8, 221]`: 158 stock features and 63 market features. The market
vector gates the stock features (temperature 5), then a width-256 projection,
sinusoidal position encoding, four-head temporal attention, two-head dense stock
attention, learned temporal pooling and scalar decoder predict normalized returns.
There are 775,041 trainable parameters. Temporal logits are unscaled; stock logits
are divided by sqrt(width/heads). Both blocks preserve the upstream normalized
residual, LayerNorm epsilon 1e-5 and dropout 0.5. Temporal pooling compares each
transformed time vector with the transformed last vector, then pools original values.

## Run

From repository root (Python 3.11):

```sh
python3.11 -m venv master_tensorflow/.venv
master_tensorflow/.venv/bin/python -m pip install -r master_tensorflow/requirements.txt
master_tensorflow/.venv/bin/python master_tensorflow/verify.py
master_tensorflow/.venv/bin/python master_tensorflow/train.py --max-dates 5 --epochs 1 --output master_tensorflow/runs/smoke
master_tensorflow/.venv/bin/python -u master_tensorflow/train.py --seed 0 --width 256 --output master_tensorflow/runs/width256_seed0
```

Choose new output directories. Full training uses one seed, at most 40 epochs,
Adam lr 1e-5, gradient value clipping +/-3, stopping on mean daily training MSE
<=0.95. `latest`, `best_validation` (IC), and threshold-or-last `selected` are
TensorFlow checkpoint prefixes including optimizer state. Automatic resume is
not implemented. Training prints running loss every 250 dates and saves epoch
histories and validation predictions. No test evaluation is performed.

## Fidelity and differences

The original model/data protocol is the verified reproduction, upstream
SJTU-DMTai/MASTER revision `de8f58557096abde4216a701b35fc4368158d111`:
Tong Li et al., *MASTER: Market-Guided Stock Transformer for Stock Price
Forecasting*, AAAI 2024, arXiv:2312.15235. Copied upstream files retain MIT terms
in LICENSE. `source_manifest.json` records the copied reference and helper origins.

Keras Dense kernels transpose PyTorch Linear weights. Four/two equal-size head
splits are equivalent for width 256. A single stateless dropout layer is called
once per head rather than storing a list; independent calls draw different masks.
A small Dense subclass matches PyTorch Linear uniform initialization bounds;
framework RNG/dropout and optimizer arithmetic differ, so same seed does not
reproduce the PyTorch trajectory. Adam epsilon is explicitly 1e-8, but Keras and
PyTorch place epsilon differently with bias correction. Architecture equivalence
is checked with transferred weights and dropout disabled, not identical training.
NumPy uses sample std (ddof=1) to match PyTorch label standardization. Stable
sorting can choose different members among exact label ties at trimming boundaries.

## Data and evaluation

Read-only trusted CSI300 Qlib samplers are loaded from
`../milestone_work/data/opensource/`; no source data is copied or rewritten.
Target is close[t+5]/close[t+1]-1. Upstream training-fit robust normalization,
clipping and missing-feature handling are preserved in the supplied features.
Training filters missing labels, trims 2.5% at each return tail and standardizes
per date; evaluation retains all stocks and masks missing labels only in metrics.
Chronological intervals are 2008-01-01 through 2020-03-31 training and
2020-04-01 through 2020-06-30 validation, excluding context rows and purging the
last five dates in each split. Sampler history is eight observations. The renewed
validation missing-stock caveat remains; validation is diagnostic for this proof
of concept. IC/RankIC are daily Pearson/Spearman means; IRs divide by population
standard deviation, without annualization. No portfolio or test improvement claim.

## Inventory

- `model.py`: PyTorch-style linear initialization, Keras gate, attention blocks, pooling and dense MASTER.
- `data.py`: NumPy adaptation of verified split, preprocessing and metric helpers.
- `train.py`: one-seed training, manifests, logs and TensorFlow checkpoints.
- `verify.py`: width-256 transferred-weight output/input-gradient, reload and synthetic learning checks.
- `reference_master.py`, `base_model.py`: unchanged copied PyTorch reference for verification.
- `LICENSE`: upstream MIT terms.
- `requirements.txt`: pinned TensorFlow, data and verification dependencies.
- `environment.txt`: installed dependency versions for this local run.
- `source_manifest.json`: copied-source paths, revision and SHA256 identities.
- `launch.json`: local background command and process ID for the requested full-width seed.
- `README.md`: setup, architecture, differences, protocol and inventory.
- `.gitignore`: excludes environments, caches, logs and generated runs.
- `.venv/`, `.cache/`, `*.log` (ignored): local dependencies, downloads and logs.
- `launch.json` (ignored): local background PID and exact launch command.
- `runs/` (ignored): generated verification report, smoke/full configs, source/data
  hashes, status, loss histories, validation predictions, source snapshots and checkpoints;
  regenerated with the commands above. No full-run success is assumed.

## Local verification

Transferred-weight width-256 verification passed: maximum absolute prediction
error 5.66e-7 and input-gradient error 1.77e-8 against the copied PyTorch model.
Exact Keras weight reload passed. On a fixed synthetic batch, twelve diagnostic
Adam updates reduced MSE from 0.48338 to 0.04056 (dropout disabled, diagnostic
learning rate 1e-4). This checks learning mechanics, not forecasting performance;
the full runner retains dropout 0.5 and learning rate 1e-5.
See `runs/verification/report.json` for the generated report.

The matched-initialization five-date real-data smoke run completed with finite
loss/gradients (mean training MSE 1.1124). Seed 0, width 256, has been launched
in the background with two TensorFlow CPU threads; see `full_run.log` and
`runs/width256_seed0/status.json`. This is a started run, not a completed result.
