# S&P 500 simple-baseline diagnostic

Checked December 3, 2026. These are **previously recorded development results**,
not a new training run or a held-out test result. The local summary already
contains a completed ridge-regression baseline (linear regression with L2
regularization). Its underlying training code and data are absent from this
checkout, so the baseline could not be rerun or independently audited here.

## Recorded comparison

Source: [data/sp500_development_summary.json](data/sp500_development_summary.json),
generated November 26, 2026; recorded protocol SHA-256
`c3d68dc47f8d2d5a9529e96c4a832665e1bb7ac1b1c723b048601fffde13b709`.
The referenced run directories `runs/yahoo/us-development-20261125/` are not
present locally. The protocol hash identifies a missing protocol; it does not
establish its contents or correctness.

| Model | Completed folds / seeds | IC | RankIC | ICIR | RankICIR |
| --- | --- | ---: | ---: | ---: | ---: |
| Ridge regression | 2020–2022 / seed 0 | 0.009006 | 0.006888 | 0.064473 | 0.051858 |
| Dense MASTER | 2020–2022 / seeds 0, 1 | -0.000600 | -0.000499 | -0.013193 | -0.012837 |

Values are equal-fold means, then equal-seed means of the summary's
`development` metrics. The summary marks ridge complete (3/3 trials) and dense
incomplete (6/9 trials; seed 2 missing). Ridge's one recorded seed is not an
estimate of training variability. IC and RankIC summarize daily cross-sectional
Pearson and Spearman correlations. Ratios above are copied from the summary;
their precise standard-deviation convention cannot be audited without the
original evaluator. No annualization or portfolio-performance claim is made.

| Development fold | Ridge RankIC | Dense RankIC, mean of seeds 0 and 1 |
| --- | ---: | ---: |
| 2020 | 0.005201 | -0.006878 |
| 2021 | 0.010027 | 0.008232 |
| 2022 | 0.005437 | -0.002851 |

Ridge is weakly positive in every fold. Dense seed 0 has a mean RankIC of
0.011031, while seed 1 has -0.012040. All six recorded paired intervals for
dense-minus-ridge RankIC include zero. Their confidence level and construction
are not supplied in this summary, so they do not establish a significant
difference. The summary itself marks ridge and dense ineligible under its
development gates; the full gate specification is unavailable locally.

## What this tells us

The existing simple baseline also has weak predictive performance. That makes
the data pipeline, feature/target alignment, preprocessing, and signal strength
worth investigating alongside MASTER's training instability. It does **not**
prove defective data, establish that MASTER is broken, or distinguish weak
market signal from a shared pipeline error. Dense seed variation also warrants
attention. Comparing these S&P results with CSI300 does not isolate a cause.

## Required for a fresh diagnostic run

Recover the original pipeline, raw/processed snapshot, and protocol before
training a matched baseline. Verify the prediction horizon and price convention,
feature availability, chronological split boundaries and label-horizon purging,
training-only preprocessing, missing-label masks, stock/date alignment, and
point-in-time index membership (or explicitly disclose fixed-constituent
survivorship bias). None of those details can be recovered reliably from this
summary alone.

Fit ridge using the same stock features, target, eligible stock-dates and splits
as MASTER; choose regularization on validation data only. Record whether it uses
the latest observation or flattens the full lookback. Keep previously inspected
2020–2022 development folds labeled as development. Report daily predictions,
IC/RankIC and their ratios, train/validation diagnostics, paired uncertainty, data
hashes, configuration and exact commands. A small synthetic known-signal check
and a shuffled-training-label control can help check the baseline mechanics and
evaluate whether measured performance exceeds a null control. They cannot certify
the real data's temporal correctness.

## Verification performed here

Loaded the source JSON and recomputed all four aggregate metrics and each fold's
RankIC from its per-trial `development` records. They agree with the candidate
summaries to within `1e-12`. Checked completion counts and the six supplied paired
intervals. No raw data, daily predictions, training run, or new performance
measurement was available; the requested fresh training remains pending those
inputs.
