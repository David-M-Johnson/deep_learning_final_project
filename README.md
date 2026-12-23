# Stock return forecasting with MASTER

We reproduced [Li et al.’s MASTER](original_paper/original_paper.pdf) and tested three ways to change how it ranks stocks. Across 611 trading days on the CSI 300, our three dense runs averaged **0.0681 test RankIC**. The authors’ released model scored **0.0691** under the same evaluation. None of our changes showed a consistent improvement.

[Project report](https://davidmcqueston.com/media/science/master-stock-return-forecasting/report.pdf) · [Per-run results](completed_run_comparison/completed_metrics.csv) · [Matched evaluation](milestone_work/verified_reproduction/reports/PUBLIC_RELEASE_TEST_RESULTS.md)

## Team contributions

| Member | Contribution |
| --- | --- |
| Marvin Widjaja | Data preprocessing, attempted S&P 500 adaptation, and report contributions. |
| David Johnson | Reproduced dense MASTER, developed temporal-recency and attention analyses, consolidated experimental results, created all figures and the slideshow, and led report writing. |
| Brian Yin | Implemented top-k attention and the ranking-loss method, and contributed to the report. |


## Reproduce the comparison figure

![Mean test RankIC and individual runs for the CSI 300 experiments](completed_run_comparison/comparison_rankic.png)

From the repository root, use Python 3.11 with NumPy, pandas and Matplotlib installed.

```sh
python -m pip install numpy pandas matplotlib
python completed_run_comparison/plot.py
```

The default command reads the [saved results](completed_run_comparison/README.md). It needs no GPU or stock data. The experiment folders below describe training from scratch.

## What changed

We tried sparse inter-stock attention, a pairwise ranking loss and a recency bias in temporal attention. The [recency experiment](temporal_attention/README.md) averaged 0.0682 test RankIC across five runs, very close to the three-run dense baseline. Unequal run counts and exploratory model selection limit this comparison.

On three separate [S&P 500 validation folds](SnP_attempt/BASELINE_DIAGNOSTIC.md), ridge regression averaged 0.0069 RankIC and dense MASTER averaged −0.0005 over its two completed seeds. Both signals were weak. Six of nine planned MASTER trials finished. These development results do not measure out-of-sample portfolio returns.

## Dataset and goal

We train on the released CSI 300 data and evaluate daily stock rankings from July 2020 through December 2022.

See [data download instructions](milestone_work/data/README.md).
Dense reproduction loads data from `milestone_work/data/opensource/`; extension
runners default to `data/opensource/` and accept `--data-dir` to select another location.

## Evaluation and results

Metrics are calculated across stocks each day, then summarized over test dates:

| Metric | Meaning |
| --- | --- |
| IC | Mean daily Pearson correlation between predicted scores and realized returns. |
| RankIC | Mean daily Spearman correlation: agreement between predicted and realized stock rankings. |
| ICIR / RankICIR | Mean daily correlation divided by its population standard deviation; not annualized. |
| MSE | Squared prediction error against standardized returns; lower is better. |

Higher IC and RankIC are better; lower MSE is better.

- **Dense MASTER:** trained widths 64, 128 and 256 with three seeds each.
  Our width-256 mean test IC / RankIC were **0.0613 / 0.0681**, close to
  **0.0654 / 0.0691** from the authors' checkpoint under the same evaluation.
- **Top-k attention:** four completed seeds each for k = 100 and 150; one each for
  k = 10 and 50.
  See [results](<top k/results.csv>).
- **Ranking loss:** completed weights 0.1 (five seeds), 0.5 (four seeds), and 1.0
  (seven seeds), with no established improvement over dense reproduction.
  See [results](<ranking loss/README.md#completed-results>).

These comparisons have unequal seed counts and remain exploratory. Top-100 was
explored after inspecting earlier test results. Dense reproduction and extension
runs use separate training runners. The [completed comparison](completed_run_comparison/README.md)
provides per-seed metrics, sample SD, SEM, LaTeX tables and rebuildable figures. Details are in the
[dense study overview](milestone_work/verified_reproduction/reports/RESULTS_OVERVIEW.md)
and [matched test report](milestone_work/verified_reproduction/reports/PUBLIC_RELEASE_TEST_RESULTS.md).

## Code and running it

| Location | Purpose |
| --- | --- |
| [verified_reproduction/](milestone_work/verified_reproduction/README.md) | Canonical dense training, checkpoint handling, evaluation and verification. Architecture: [vendor/master.py](milestone_work/verified_reproduction/vendor/master.py). |
| [master_tensorflow/](master_tensorflow/README.md) | Separate TensorFlow implementation, data pipeline, training scripts, verification and imported-code provenance. |
| [top k/](<top k/README.md>) | Dense/top-k architecture, extension training and correctness tests. |
| [ranking loss/](<ranking loss/README.md>) | Pairwise ranking objective and matched MSE-control experiments; reuses the top-k package's dense model. |
| [weight_editing/](weight_editing/README.md) | Exploratory direct parameter editing: activation/head/gate/neuron searches, controls and seed transfer; validation-only parent/edit selection, including a five-finalist campaign with separately invoked frozen-list test evaluation and canonical dense/unedited-parent comparisons; preserved originals, no gradient training. |
| [milestone_figures/](milestone_work/milestone_figures/README.md) | Report figures, captions, builder and plotted-value provenance. |
| [SnP_attempt/](SnP_attempt/README.md) | Rebuildable CSI300/S&P 500 validation RankIC comparison with sample-SD error bars across plotted seed/fold observations, input summaries, captions and figure provenance; protocols differ. [Baseline diagnostic](SnP_attempt/BASELINE_DIAGNOSTIC.md) audits the recorded ridge/dense comparison and documents missing inputs for a fresh run. |
| [completed_run_comparison/](completed_run_comparison/README.md) | Snapshot and rebuildable four-metric plots and zoomed RankIC forest plots with aligned method, seed-count and uncertainty columns in the main figure of completed width-256 dense, top-k, ranking-loss (weights 0.1, 0.5 and 1.0) and temporal-recency test results, with paper-ready PNG/SVG/PDF exports, per-seed CSV data, sample-SD/SEM summaries, LaTeX tables, seed counts, explicit rerun selection and provenance. |
| [attention_diagnostics/](attention_diagnostics/README.md) | Rebuildable dense-attention concentration, top-100 sector count/weight-share enrichment and direct dense-versus-trained-top-100 sector-mass figures (including standalone difference and top-100-versus-random-100 PNGs), with raw summaries, fixed-checkpoint extraction and official CSRC snapshot provenance. |
| [misc_artifacts/](misc_artifacts/README.md) | Slide-ready architecture diagrams and a data-format visual, with source builders and presentation exports. |
| [original_paper/](original_paper/) | Read-only paper and upstream reference implementation. |
| [codebase_walkthrough.pdf](codebase_walkthrough.pdf) | Code-first TA review guide with colorized, line-numbered source excerpts explaining model setup, tensor flow, training, checkpoints, extensions, and evaluation (20 pages). |

`milestone_work/base_model/` is an earlier baseline copy. `sandbox/` and
`david/reproduction/` are local development work, not the submission entry points.
Detailed source inventories and experiment protocols live in the linked READMEs.

Commands below use Python 3.11 on macOS/Linux. Start each block from the
repository root. Download and extract the three CSI300 pickle files to
`milestone_work/data/opensource/` before training. Use a new output directory
when repeating a run. Fresh-install and smoke-test checks are documented
[here](milestone_work/verified_reproduction/reports/COMMAND_VERIFICATION.md).

Initialize the pinned reference checkout and install the dense environment:

```bash
git submodule update --init original_paper/MASTER
python3.11 -m venv milestone_work/.venv
milestone_work/.venv/bin/python -m pip install -r milestone_work/verified_reproduction/requirements.txt

cd milestone_work/verified_reproduction
# Check checkpoint saving and reloading; no dataset required.
../.venv/bin/python test_checkpoints.py
# After downloading data: short training check.
../.venv/bin/python train.py --width 64 --max-dates 5 --epochs 1 --output runs/new-smoke
# Full width-256 baseline; choose a new output directory.
../.venv/bin/python train.py --width 256 --seeds 0 1 2 --output runs/new-width256
```

**Top-k and ranking-loss setup.** From the repository root, create a separate
extension environment (Python 3.11). This installs dependencies for both methods:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r "ranking loss/requirements.txt"
```

The commands below reuse the CSI300 files in `milestone_work/data/opensource/`.
Choose new output directories for each run.

**Top-k attention.** From the repository root:

```bash
cd "top k"
../.venv/bin/python -m pytest -q
# Short training check.
../.venv/bin/python -m src.train --mode topk --k 10 \
  --data-dir ../milestone_work/data/opensource \
  --limit-dates 5 --epochs 1 --output runs/new-smoke
# Full training and final test evaluation.
../.venv/bin/python -m src.train --mode topk --k 10 \
  --data-dir ../milestone_work/data/opensource \
  --output runs/new-top10-seed0 --evaluate-test
```

Use `--k 50` or `--k 100` for other neighbor counts, or `--mode dense` for a
matched dense control. Defaults are width 256 and seed 0.

**Ranking loss.** From the repository root:

```bash
cd "ranking loss"
../.venv/bin/python -m pytest -q
# Short training check.
../.venv/bin/python -m ranking_experiment.train --ranking-weight 0.1 \
  --data-dir ../milestone_work/data/opensource \
  --limit-dates 5 --epochs 1 --output runs/new-smoke
# Full ranking-loss model and matched MSE-only control.
../.venv/bin/python -m ranking_experiment.train --ranking-weight 0.1 \
  --data-dir ../milestone_work/data/opensource \
  --output runs/new-ranking-seed0 --evaluate-test
../.venv/bin/python -m ranking_experiment.train --ranking-weight 0 \
  --data-dir ../milestone_work/data/opensource \
  --output runs/new-mse-seed0 --evaluate-test
```

Ranking loss uses dense attention and adds a pairwise ranking term to MSE;
weight `0` gives the MSE-only control. Both stop on the MSE component at `0.95`,
or after 40 epochs. Test evaluation occurs after training.
See the [top-k protocol](<top k/README.md>) and
[ranking-loss protocol](<ranking loss/README.md>) for details.

## Paper figures and raw results

- [Completed experiment comparison](completed_run_comparison/comparison_rankic.png),
  [per-seed metrics](completed_run_comparison/completed_metrics.csv), and
  [uncertainty summaries](completed_run_comparison/summary_uncertainty.csv).
- [Attention concentration](attention_diagnostics/output/attention_concentration.png)
  and [sector structure](attention_diagnostics/README.md): fixed-checkpoint,
  post-hoc diagnostics with explicit random and dense baselines, raw summaries,
  and retrospective classification caveats.
- [CSI300/S&P 500 validation comparison](SnP_attempt/output/sp500_vs_csi300_validation.png)
  and [S&P baseline diagnostic](SnP_attempt/BASELINE_DIAGNOSTIC.md): weak recorded
  S&P learning for both MASTER and a simpler ridge model; protocols differ and
  original S&P raw inputs are unavailable locally for a fresh reproduction.

Rebuild commands and dependencies are in each linked directory README. Compact
figure inputs and exports are versioned; downloaded datasets, checkpoints, caches
and full training artifacts stay outside Git.

## Milestone figures

- [Three-seed validation comparison](milestone_work/milestone_figures/01_three_seed_validation.png)
- [Matched width-256 test comparison](milestone_work/milestone_figures/02_matched_test_reproduction.png)

## Download trained models

The original full selected checkpoints for top-10, top-50, top-100, ranking loss
and its dense MSE control are attached to the [CSI300 seed-0 release](https://github.com/David-M-Johnson/deep_learning_final_project/releases/tag/csi300-seed0-checkpoints-v1).
Each `*-training.pt` file is about 9 MB and includes weights, optimizer state and
training metadata. The release includes a checksum manifest and loading instructions.
Datasets remain separate; checkpoints are not downloaded automatically by `git pull`.

## References

- Tong Li et al. *MASTER: Market-Guided Stock Transformer for Stock Price Forecasting*. AAAI 2024, 38(1), 162–170. [Paper](original_paper/original_paper.pdf); [arXiv](https://arxiv.org/abs/2312.15235).
- [Official MASTER implementation](https://github.com/SJTU-DMTai/MASTER), revision `de8f58557096abde4216a701b35fc4368158d111`, under the [MIT license](milestone_work/verified_reproduction/vendor/LICENSE).

---

This README was AI-generated based on specific instructions provided by the project team.

## Updated top-k results through seed 3

The [top-k experiment README](<top k/README.md>) now reports four-seed (0--3)
comparisons, with [per-run results](<top k/results.csv>),
[means and sample standard deviations](<top k/summary.csv>),
[epoch histories](<top k/epoch_metrics.csv>) and
[data provenance](<top k/results_provenance.json>). Dense has the highest mean IC
and RankIC among these matched four-seed comparisons; no reliable top-k improvement
is established. Seed 4 is excluded from this published snapshot.

## Five-seed ranking and random-neighbor controls

`run_five_seed_controls.py` runs width-256 CSI300 ranking-loss models (weight 0.1)
for seeds 0–4, followed by five random-100 MSE controls with the same seeds.
This fresh campaign reruns ranking seed 0 to keep complete artifacts together;
it replaces that seed in the campaign rather than counting it twice. Each run
uses the existing 40-epoch budget, MSE stopping threshold 0.95, chronological
splits, preprocessing and test evaluator. The ranking objective is pairwise
logistic loss, not a differentiable RankIC objective.

```bash
.venv/bin/python run_five_seed_controls.py --dry-run --output runs/five_seed_controls
.venv/bin/python run_five_seed_controls.py --output runs/five_seed_controls
```

Use `--random-k 10 50 100` for five runs at each neighbor count. Default k=100
matches the strongest preliminary top-k result. Random mode samples uniformly
without replacement independently per target, time and head. Self is eligible,
not forced, and counts within k. Training resamples each forward using a separate
CPU RNG seeded by the run seed; its state is saved in checkpoints. Evaluation
uses deterministic positional masks for each batch shape (the same mask across
heads), independent of training duration. These are not fixed stock-identity
neighbors; membership and filtering can change between dates. The control still
computes dense logits, so no efficiency improvement is claimed.

Generated `runs/` campaign directories are ignored: `plan.json`, `status.json`,
per-run logs, checkpoints, data/source hashes, histories, daily predictions and
`metrics.csv` are regenerated by the launcher. Completed runs are skipped when
restarting the same plan; an interrupted individual training run must be moved
aside before retrying because training does not support checkpoint resume.
Smoke mode (`--smoke`) uses width 256 and five dates per split for one epoch,
without test evaluation. The committed comparison includes all five completed
weight-0.1 ranking seeds. Random-neighbor campaign completion and performance
are not established by the launcher or this comparison snapshot.

## Soft recency temporal experiment

[temporal_attention/README.md](temporal_attention/README.md) documents an independent
width-256 MASTER variant using a soft temporal key-age prior with a fixed
four-observation half-life and the same eight-observation CSI300 inputs.
`run_temporal_seeds.py` launches seeds 0–4, retaining the original MSE training
protocol and dense inter-stock attention. The directory inventory, attribution,
checks, exact commands and generated output descriptions are in its README.
Existing experiment code and reference sources are unchanged by this addition.
Five completed seeds (0–4) have mean test RankIC 0.0682, compared with 0.0681
for the three-seed canonical dense reproduction. This small descriptive difference
does not establish an improvement; see the completed comparison for seed variability.
