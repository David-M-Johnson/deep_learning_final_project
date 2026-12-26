# Extending MASTER: sparse attention, ranking-aware loss and temporal recency

[Project report](https://davidmcqueston.com/media/science/master-stock-return-forecasting/report.pdf) · [Per-run results](completed_run_comparison/completed_metrics.csv) · [Matched evaluation](milestone_work/verified_reproduction/reports/PUBLIC_RELEASE_TEST_RESULTS.md)

We reproduce Li et al.’s Market-Guided Stock Transformer (MASTER) and test three changes: top-k attention, a ranking-aware loss, and recency-biased temporal attention. Averaged over three seeds, the reproduction’s RankIC was 0.0681, compared with 0.0691 for the authors’ released checkpoint. None of the three modifications showed a clear improvement over dense MASTER.

MASTER uses intra-stock attention to capture temporal patterns within each stock and inter-stock attention to capture relationships between stocks. Each prediction uses eight trading observations with 158 stock-level features and 63 market-level features. Market information guides the reweighting of stock features before temporal and inter-stock attention produce one predicted normalized return per stock.

## Data and evaluation

We use the authors’ renewed public CSI300 dataset with chronological splits:

| Split | Period |
| --- | --- |
| Training | January 2008–March 2020 |
| Validation | April–June 2020 |
| Test | July 2020–December 2022 |

The return target is `close[t+5] / close[t+1] - 1`. Cross-sectional normalization standardizes each retained stock’s return using the mean and sample standard deviation of the stocks’ returns on the same date.

Each day, the model assigns a score to every stock in the index. We compare these scores with the stocks’ subsequent returns and average the correlations over the test period.

| Metric | Definition |
| --- | --- |
| IC | Mean daily Pearson correlation between predicted scores and realized returns |
| RankIC | Mean daily Spearman correlation between predicted and realized returns |
| ICIR / RankICIR | Mean daily correlation divided by its population standard deviation, without annualization |
| MSE | Mean squared error against standardized returns |

RankIC measures how well the model orders stocks by future returns, so we use it as the primary metric. These experiments evaluate forecasts. A trading strategy would also require portfolio rules, transaction costs and risk assumptions.

## Methods

### Top-k inter-stock attention

We replaced dense inter-stock attention with top-k attention, restricting each stock’s attention to the k highest-scoring stocks. We select the top-k attention scores separately for each attention head and time step. We compute the full attention score matrix, mask everything but the top k entries, and apply a softmax.

We tested k = 10, 50, 100 and 150. Because the implementation still computes all pairwise attention scores before it applies the mask, it does not reduce the cost of computing those scores.

### Ranking-aware loss

For ranking-aware loss, we add a component to the loss function that penalizes misranked stocks:

```text
Loss = MSE + λ × pairwise logistic loss
```

MSE penalizes predictions that differ in size from the normalized realized returns. The pairwise term penalizes the model when stocks are misranked relative to each other. We tested λ = 0.1, 0.5 and 1.0.

### Recency-biased attention

We tested whether giving recent observations more weight would improve predictions. We kept the eight-day input window and used a recency bias with a four-trading-day half-life.

The bias is added to the attention logits before the softmax. If two observations have equal scores, an observation from yesterday receives twice the weight of one from five trading days ago. The experiment retains dense inter-stock attention and the original MSE objective.

## Results

We evaluated the authors’ released MASTER checkpoint alongside three width-256 MASTER models trained from random initialization with seeds 0–2. We used the same public CSI300 test data and the same correlation evaluator for all four checkpoints. The test period covered 611 trading days from July 2020 through December 2022.

Our mean test RankIC was **0.0681 ± 0.0043**, close to the released checkpoint’s **0.0691**. Our mean IC was **0.0613**, compared with **0.0654** for the released checkpoint. The uncertainty here and in the table is the sample standard deviation across seeds.

![Mean test RankIC and individual runs for the CSI300 experiments](completed_run_comparison/comparison_rankic.png)

| Method | Seed IDs | Test RankIC |
| --- | --- | ---: |
| Dense reproduction | 0–2 | 0.0681 ± 0.0043 |
| Dense (top-k control) | 0–3 | 0.0668 ± 0.0044 |
| Top-10 attention | 0 | 0.0574 |
| Top-50 attention | 0 | 0.0653 |
| Top-100 attention | 0–3 | 0.0644 ± 0.0036 |
| Top-150 attention | 0–3 | 0.0644 ± 0.0037 |
| Ranking loss (λ = 0.1) | 0–4 | 0.0679 ± 0.0041 |
| Ranking loss (λ = 0.5) | 0–3 | 0.0669 ± 0.0049 |
| Ranking loss (λ = 1.0) | 1–7 | 0.0678 ± 0.0052 |
| Temporal recency | 0–4 | 0.0682 ± 0.0051 |

Seed ID ranges are inclusive. Single-seed entries have no estimate of variation across seeds. We list both dense baselines because the experiments used different training runners.

Top-100 and top-150 improved IC and RankIC at seed zero, but those gains disappeared after we averaged over four seeds. Dense attention had higher mean IC and RankIC than top-100 and top-150 across seeds 0–3. Ranking penalties and recency-biased attention produced mean RankIC values close to the dense reproduction.

The clearest lesson was that gains from one seed may not hold across additional runs. We chose to pursue top-100 and top-150 after we saw initial test results, and the experiments used different seed sets and training runners. These comparisons are exploratory. They do not establish identical training to the original paper or reproduce its unavailable proprietary data.

The [completed comparison](completed_run_comparison/README.md) provides per-seed metrics, sample SD, SEM, LaTeX tables and rebuildable figures. The [top-k results](<top k/summary.csv>) give the matched four-seed dense control.

## Attention structure

The top 100 neighbors receive **63.1%** of the total attention mass, compared with **33.3%** under uniform attention. Within-sector connections are generally less frequent than expected under uniform random selection after adjustment for sector size.

These are post-hoc diagnostics of a fixed checkpoint. The [attention analysis](attention_diagnostics/README.md) includes dense, top-100 and random-100 comparisons, raw summaries and caveats about retrospective sector classification.

## S&P 500 adaptation

We also tried to adapt MASTER to the S&P 500 using Yahoo Finance data. The adaptation required reconstructed stock features and U.S. market inputs for the market gate.

Across three recorded 2020–2022 development folds, MASTER achieved a mean RankIC of approximately **−0.0005** over two completed seeds. Ridge regression achieved **0.0069**. Only six of the nine planned MASTER trials finished. We could not tell whether the weak performance came from preprocessing, feature construction, market signal or training.

These folds served development rather than a final test. The [baseline diagnostic](SnP_attempt/BASELINE_DIAGNOSTIC.md) records the comparison and the missing raw inputs for a fresh reproduction.

## Reproduce the comparison figure

Run these commands from the repository root with Python 3.11. The saved results are sufficient, so this figure requires neither a GPU nor the original stock data.

```sh
python -m pip install numpy pandas matplotlib
python completed_run_comparison/plot.py
```

## Code

| Location | Purpose |
| --- | --- |
| [verified_reproduction/](milestone_work/verified_reproduction/README.md) | Train and evaluate the dense model, save checkpoints and verify the results. The architecture is in [vendor/master.py](milestone_work/verified_reproduction/vendor/master.py). |
| [master_tensorflow/](master_tensorflow/README.md) | Separate TensorFlow implementation, data pipeline, training scripts, verification and imported-code provenance. |
| [top k/](<top k/README.md>) | Dense/top-k architecture, extension training and correctness tests. |
| [ranking loss/](<ranking loss/README.md>) | Pairwise ranking loss and MSE controls using the dense model from the top-k package. |
| [weight_editing/](weight_editing/README.md) | Experiments that edit a trained model directly. The code keeps the original checkpoints, uses validation data to select edits and evaluates a fixed list of five finalists separately. |
| [milestone_figures/](milestone_work/milestone_figures/README.md) | Report figures, captions, builder and plotted-value provenance. |
| [SnP_attempt/](SnP_attempt/README.md) | CSI 300 and S&P 500 validation plots, inputs and error bars. The [baseline diagnostic](SnP_attempt/BASELINE_DIAGNOSTIC.md) explains the ridge comparison and which inputs are missing for a fresh run. |
| [completed_run_comparison/](completed_run_comparison/README.md) | Per-seed results, uncertainty estimates, figures and LaTeX tables for the dense model and the three extensions. The README explains which reruns we used. |
| [attention_diagnostics/](attention_diagnostics/README.md) | Plots and source data showing how attention varies across stocks and sectors, including dense, top-100 and random-100 comparisons. |
| [misc_artifacts/](misc_artifacts/README.md) | Slide-ready architecture diagrams and a data-format visual, with source builders and presentation exports. |
| [original_paper/](original_paper/) | Read-only paper and upstream reference implementation. |
| [codebase_walkthrough.pdf](codebase_walkthrough.pdf) | A 20-page walkthrough of the model, training and evaluation with line-numbered excerpts from the code. |

`milestone_work/base_model/` is an earlier baseline copy. `sandbox/` and `david/reproduction/` contain local development work. Detailed source inventories and experiment protocols remain in the linked READMEs.

<details>
<summary>Training commands and environment setup</summary>

Commands below use Python 3.11 on macOS/Linux. Start each block from the
repository root. Download and extract the three CSI300 pickle files to
`milestone_work/data/opensource/` before training. Use a new output directory
when you repeat a run. Fresh-install and smoke-test checks are documented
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

</details>

## Additional experiments and artifacts

- [Five-seed controls](run_five_seed_controls.py): launcher for ranking-loss and random-neighbor campaigns. The [top-k documentation](<top k/README.md>) describes random masks and the experiment protocol. Launcher availability does not establish completed random-neighbor results.
- [Temporal recency](temporal_attention/README.md): architecture, attribution, checks and commands for the five-seed recency experiment.
- [Attention concentration](attention_diagnostics/output/attention_concentration.png) and [sector structure](attention_diagnostics/README.md): fixed-checkpoint diagnostics and source data.
- [CSI300/S&P 500 validation comparison](SnP_attempt/output/sp500_vs_csi300_validation.png): recorded validation performance and uncertainty.
- [Three-seed validation comparison](milestone_work/milestone_figures/01_three_seed_validation.png) and [matched test comparison](milestone_work/milestone_figures/02_matched_test_reproduction.png): reproduction figures.

Compact figure inputs and exports are versioned. Downloaded datasets, checkpoints, caches and full training artifacts stay outside Git.

## Download trained models

The original full selected checkpoints for top-10, top-50, top-100, ranking loss
and its dense MSE control are attached to the [CSI300 seed-0 release](https://github.com/David-M-Johnson/deep_learning_final_project/releases/tag/csi300-seed0-checkpoints-v1).
Each `*-training.pt` file is about 9 MB and includes weights, optimizer state and
training metadata. The release includes a checksum manifest and loading instructions.
Datasets remain separate; checkpoints are not downloaded automatically by `git pull`.

## Contributors

| Member | Contribution |
| --- | --- |
| Marvin Widjaja | Preprocessed the data, worked on adapting MASTER to the S&P 500 and contributed to the report. |
| David Johnson | Reproduced the dense model, tested the recency hypothesis, analyzed the attention weights, compiled the results, made the figures and slides, and led the write-up. |
| Brian Yin | Implemented top-k attention and the ranking loss and contributed to the report. |

## References

- Tong Li et al. *MASTER: Market-Guided Stock Transformer for Stock Price Forecasting*. AAAI 2024, 38(1), 162–170. [Paper](original_paper/original_paper.pdf); [arXiv](https://arxiv.org/abs/2312.15235).
- [Official MASTER implementation](https://github.com/SJTU-DMTai/MASTER), revision `de8f58557096abde4216a701b35fc4368158d111`, under the [MIT license](milestone_work/verified_reproduction/vendor/LICENSE).

---

This README was AI-generated based on specific instructions provided by the project team.
