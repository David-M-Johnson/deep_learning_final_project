# Soft recency temporal attention

Independent width-256 MASTER experiment. Eight-observation CSI300 inputs and
all inter-stock connections are preserved. Temporal logits receive a fixed
key-age bias `-log(2) * age / 4`, where age zero is the newest observation.
Thus a key four observations older receives half the unnormalized weight at
identical learned logits. All eight keys remain eligible for every query;
this is a soft recency prior, not causal masking or a 30-day input experiment.
Half-life 4 was fixed before test evaluation; no tuning or improvement is claimed.
Historical positions may attend to later positions inside the supplied historical
window, just as in MASTER; all inputs precede the prediction target.

PyTorch scaled_dot_product_attention uses scale=1 to preserve MASTER's unscaled
temporal logits and the original attention dropout rate during training.
Evaluation disables dropout. The bias has only T entries and broadcasts without
building per-stock copies. Optimized backend selection is device dependent;
no measured end-to-end speedup is claimed. Complexity remains quadratic in T,
which is eight; dense stock attention remains the dominant larger interaction.

Source: copied from project `top k/src` and adapted locally, ultimately
SJTU-DMTai/MASTER revision de8f58557096abde4216a701b35fc4368158d111,
Li et al., AAAI 2024; MIT license in THIRD_PARTY_MASTER_LICENSE.
No existing runner or reference code was modified. The copied model retains
unused dense/topk/random stock modes, but this experiment permits dense only.

From repository root:

```bash
.venv/bin/python -m temporal_attention.check
.venv/bin/python run_temporal_seeds.py --smoke --output runs/temporal_recency_smoke
.venv/bin/python run_temporal_seeds.py --output runs/temporal_recency_seeds
```

Five seeds 0–4 run sequentially on CPU, width 256, four temporal/two stock heads,
dropout .5, beta 5, Adam 1e-5, MSE threshold .95 or 40 epochs. Data preprocessing,
chronological splits, boundary purges and metrics follow the existing top-k
protocol, including its diagnostic-validation caveat. Full runs score the
previously inspected July 2020–December 2022 test period. This is exploratory.
Initialization seeds are preserved, but fused attention dropout need not consume
RNG identically to the historical baseline. Concurrent campaigns share hardware,
so their wall times do not establish a fair performance comparison.

Inventory:

- `model.py`: independent attributed MASTER with soft temporal recency bias.
- `train.py`: frozen data/evaluation/training runner plus recency metadata.
- `check.py`: explicit attention algebra, half-life and finite-gradient checks.
- `__init__.py`: package marker.
- `THIRD_PARTY_MASTER_LICENSE`: upstream MIT terms.
- `README.md`: method, commands, provenance and limitations.
- Root `run_temporal_seeds.py`: five-seed launcher, snapshots, logs, status,
  per-seed metrics and mean/sample-standard-deviation summary.
- Ignored `runs/temporal_recency_*`: regenerated manifests, snapshots, checkpoints,
  predictions, histories, logs and summary files. Earlier `runs/temporal_smoke`
  contains development-only four-step causal smoke runs, not this experiment.
