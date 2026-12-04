# Direct weight-editing pilot

This exploratory experiment copies temporal-recency seed 2, the highest test
RankIC checkpoint among the scanned local extension runs (0.074531735).
The parent remains unchanged. There are no gradient updates or new training.
The model and evaluator are imported from `../temporal_attention/`; MASTER
provenance and its MIT license remain documented there. This runner is project code.

The fixed candidate list contains 18 independent tensor edits plus the original:
gate logit and bias scaling, temporal/stock query and key scaling, temporal pooling
scaling, input bias shrinkage, feed-forward output scaling, decoder bias removal,
and a positive output-scaling control. Each edit starts from the same original.
Scaling both Q and K by a factor scales their dot products by its square.
Changing only the final affine output should preserve correlations and rankings,
apart from floating-point roundoff; it is a control, not an expected improvement.

Selection maximizes daily mean validation RankIC, with the unedited model eligible
and winning exact ties. Only the original and selected model are evaluated on test.
The prior CSI300 feature/target/preprocessing/universe definitions and metric
definitions are reused unchanged. Validation is April--June 2020 with five tail
dates purged; test is July 2020--December 2022 (611 dates).

The parent was chosen using an already inspected test period. Validation also
has an unresolved upstream preprocessing caveat. These are exploratory diagnostics,
not an unbiased estimate of improvement or evidence that edits generalize.
No portfolio, transaction-cost, or excess-return evaluation is included.

Run from the repository root (a new output path is required):

```sh
.venv/bin/python -u weight_editing/run.py --output runs/direct_weight_edits_v1
```

## File inventory

| Path | Purpose |
| --- | --- |
| `run.py` | Fixed parameter-edit sweep, validation selection, copied checkpoint, integrity checks and paired test evaluations. |
| `explore.py` | Activation diagnostics, fixed head/gate/neuron/direction searches and matched random-target controls, chronological validation confirmation, five-seed rule transfer and paired daily bootstrap intervals. |
| `transfer.py` | Repeats the fixed candidate search on seeds 0 and 1, combines discovery with seed 2, selects shared rules with nonnegative search gains on all three seeds, and evaluates transfer to seeds 3 and 4 before reporting discovery-seed tests. |
| `controls.py` | Isolates best structured-neuron, random-neuron and random-direction recipes from the already frozen v2 validation search; evaluates them across five seeds without further candidate tuning. |
| `check.py` | Checks rank-one projection math, head/gate/neuron tensor boundaries, no-op equivalence and source immutability on a real checkpoint. |
| `summarize.py` | Summarizes per-seed metrics and paired date-block uncertainty for all seeds and transfer seeds 3--4, resampling dates jointly across seeds. |
| `plot_results.py` | Draws paired RankIC changes, seed observations and conditional date-block intervals from completed result summaries. |
| `validation_selected.py` | Re-evaluates available full-data trained snapshots on common validation dates, selects the parent and subsequent tensor edits by validation RankIC alone, freezes the selection, then evaluates parent and winner on test. |
| `validation_selected_v2.py` | Pre-registered noise-aware variant: `last.pt`-only, multi-seed parent group; edits must improve every seed and both validation halves, have a positive bootstrap lower bound and beat the best random control; otherwise the original is kept. Test is evaluated once after freezing. |
| `validation_finalists.py` | Separately invoked validation selection and frozen-list test evaluation: five best distinct original runs, 13 fixed tensor recipes per parent, global top five finalists, paired parent and canonical three-seed dense comparisons. |
| `README.md` | Protocol, reproduction command, limitations and inventory. |
| `results_v1.json` | Small saved pilot result, parent hash, exact candidate plan, paired test metrics, integrity checks and bootstrap uncertainty. |
| `results_v2.json` | Saved extended-search finalists, per-seed metrics, integrity hashes and aggregate paired uncertainty. |
| `results_controls.json` | Isolated neuron/direction controls, per-seed metrics and aggregate paired uncertainty. |
| `results_v3.json` | Shared-rule discovery and transfer results, including the fixed pilot rule on five seeds. |
| `results_v4.json` | Robust joint-grid finalists and cross-seed results; structured selection recovers the pilot rule. |
| `results_norm_controls.json` | Same-norm random-output rank-one control results and paired uncertainty. |
| `results_finalists_20261203.json` | Completed five-finalist validation-only selection, frozen checkpoint/source hashes, fixed protocol, test/parent/dense baseline metrics, conditional paired uncertainty and verification. |
| `comparison.png`, `comparison.svg` | Paired test RankIC changes with seed observations and conditional date-block intervals, generated by `plot_results.py`. |
| `../runs/direct_weight_edits_v1/` (ignored) | Original checkpoint copy, source snapshot, frozen protocol and tensor names/factors, validation scores, selected inference-only checkpoint, data hashes, status, paired test predictions/daily metrics and final results. Regenerated by the command above; requires trusted local checkpoint and sampler files. |
| `../runs/direct_weight_edits_v2*/` (ignored) | Smoke/full extended experiments: source snapshots, fixed candidate protocol, training-derived diagnostics/directions, all validation scores, frozen finalists, per-seed inference checkpoints and daily test scores, paired uncertainty, hashes and status. |
| `../runs/direct_weight_edits_v3/` (ignored) | Pooled-discovery search scores, frozen cross-seed recipes, diagnostic directions, copied scripts, per-seed inference checkpoints/daily metrics, results, hashes and status; generated with `transfer.py`. |
| `../runs/direct_weight_edits_controls/` (ignored) | Frozen neuron/direction control finalists, saved edits, per-seed daily test metrics, protocol, source hashes and results from `controls.py`. |
| `../runs/direct_weight_edits_norm_controls/` (ignored) | Sixteen random-output rank-one controls matched to the stock-PC edit's perturbation norm, validation selection, saved finalist and five-seed test evaluation. |
| `../runs/direct_weight_edits_v4*/` (ignored) | Initial cancelled plan and completed or active robust joint-grid experiment; search scores, checkpoints, protocols, per-seed daily metrics and hashes as in v3. |
| `../runs/validation_selected_weight_edits_v2/` (ignored) | Protocol, `last.pt` validation scores and group ranking, per-seed copied originals/diagnostics/frozen checkpoints, all recipe validation gains with eligibility, selection record, per-seed test daily scores and results. The log is `../runs/validation_selected_v2.log`. |
| `../runs/validation_selected_weight_edits_v1/` (ignored) | Validation-only parent ranking and exclusions, copied parent/source, training activation diagnostics, complete validation edit scores, frozen selected checkpoint and selection record, paired test metrics/daily scores, hashes and status. |
| `../runs/validation_finalists*_20261203/` (ignored) | New five-finalist campaign and validation-only smoke artifacts: fixed protocol and source hashes, fresh parent scores/exclusions, training diagnostics, all edit validation daily scores, immutable finalist selection/checkpoints, test-start boundary, paired daily test metrics and final results. Regenerated with `validation_finalists.py`; no training. |

## Extended exploration protocol

```sh
.venv/bin/python -u weight_editing/explore.py --smoke --output runs/direct_weight_edits_v2_smoke
.venv/bin/python -u weight_editing/explore.py --output runs/direct_weight_edits_v2
.venv/bin/python -u weight_editing/transfer.py --output runs/direct_weight_edits_v3
.venv/bin/python -u weight_editing/controls.py --output runs/direct_weight_edits_controls
.venv/bin/python -u weight_editing/controls.py --norm-matched-direction --output runs/direct_weight_edits_norm_controls
.venv/bin/python -u weight_editing/transfer.py --joint-grid --previous runs/direct_weight_edits_v3 --output runs/direct_weight_edits_v4_robust
.venv/bin/python weight_editing/check.py
.venv/bin/python weight_editing/summarize.py runs/direct_weight_edits_v2 --output weight_editing/results_v2.json
.venv/bin/python weight_editing/summarize.py runs/direct_weight_edits_controls --output weight_editing/results_controls.json
.venv/bin/python weight_editing/summarize.py runs/direct_weight_edits_norm_controls --output weight_editing/results_norm_controls.json
.venv/bin/python weight_editing/summarize.py runs/direct_weight_edits_v3 --output weight_editing/results_v3.json
.venv/bin/python weight_editing/summarize.py runs/direct_weight_edits_v4_robust --output weight_editing/results_v4.json
.venv/bin/python weight_editing/plot_results.py
```

Seed 2 remains the discovery checkpoint. Directions, gate rankings and neuron
rankings use the last 60 purged training dates (already seen during training).
The first 27 validation dates select one winner per family; the final 27 report
confirmation without changing that selection. Candidates include individual and
global Q/K scaling, head value attenuation, high-activation gate-row shrinkage,
large-contribution neuron shrinkage, and suppressing either the leading activation
PC or a direction correlated with cross-sectional rank error in FFN outputs.
The latter is supervised diagnostic construction, not gradient training. Directions
and rankings are recomputed on the same training dates for each transfer seed.

There is one random-target/direction control per structured recipe, preserving
its shape and strength. Global gate controls use norm-matched additive noise.
Global Q/K row permutation touches every row and therefore equals its structured
counterpart: these are exact shared baselines, not independent random searches.
Other controls match edit counts but do not generally match perturbation norms.
The baseline is eligible in every family. One combination of the three structured
family winners is also frozen before testing. All four family winners, combination
and original are evaluated across temporal seeds 0--4, with daily paired circular
block bootstrap intervals (20 dates, 3,000 replicates, seed 0). Baseline seed 2
is the discovery model, and all test dates have already been inspected. Neither
the confirmation split nor seed transfer constitutes a fresh market holdout.
The smoke run has three training and six validation/test dates and cannot support
a forecasting claim. No search code modifies an original source checkpoint.

The v3 pass uses the same fixed recipe list on discovery seeds 0--2. Within each
family it maximizes average search improvement, requiring a nonnegative search
gain on each discovery seed. The unedited model wins ties. The later validation
half is reported without selecting on it. Shared recipes, their combination and
the fixed pilot temporal-QK factor of 0.8 are frozen before v3 test evaluation.
Seeds 3 and 4 are reported first as seed transfer; seeds 0--2 are also evaluated.
Every test date remains previously inspected, and this is not a fresh holdout.

The final v4 grid combines temporal Q/K scales 0.4, 0.5, 0.65, 0.8, 0.9 and 1.0
with stock-FFN principal-direction suppression strengths 0, 0.15, 0.3, 0.6 and 0.9.
Thirty random-direction counterparts retain the same temporal scaling and replace
the learned PC by a seeded random unit direction. This is a control for the
activation-derived component, not for the entire two-part edit. It uses the same
three discovery seeds, but requires nonnegative improvement in all six seed/half
cells and maximizes average gain over those cells. Both validation halves are used
for selection, so no untouched validation confirmation remains. It was designed
after v2 exploratory test results had been seen, so it is adaptive exploratory work.

Design references (no research editing implementation was imported):
[Takehi et al., Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/),
[Fan et al., Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885),
and [Ling et al., Self-WSP](https://arxiv.org/abs/2611.28833).
These motivate activation-informed projections, explicit failure diagnostics,
matched random controls and separating development selection from generalization.

The norm-matched control pass keeps the stock-PC input direction and strength 0.6,
but replaces the output direction of its rank-one weight/bias update by each of
16 seeded random unit vectors. It checks that the full parameter-difference norm
matches the PC edit, selects on early seed-2 validation only, then tests the fixed
rule on five seeds. This is a randomized output intervention, not an orthogonal
projection. Original checkpoints and prior selected recipes remain preserved.

## Extended results, December 2, 2026

All comparisons below use the same five temporal-recency checkpoints, seeds 0--4,
and 611 CSI300 test dates. These are direct edits with no gradient updates.
This baseline is the temporal-recency model, not the weight-1 ranking model or
the separate canonical dense reproduction. The discovery parent is seed 2.

| Edit rule | Mean test RankIC (%) | Change (percentage points) | Conditional paired 95% interval for change |
| --- | ---: | ---: | --- |
| Original temporal model | 6.818 | 0 | -- |
| Temporal Q/K weights multiplied by 0.8 | 6.863 | +0.045 | [-0.101, +0.183] |
| Suppress stock-FFN principal activation direction | 6.874 | +0.055 | [-0.056, +0.166] |
| Zero 64 high-contribution stock-FFN neuron output columns | 6.894 | +0.075 | [-0.112, +0.257] |
| Random 64-neuron output-column control | 6.878 | +0.060 | [-0.057, +0.174] |
| Same-norm random-output direction control | 6.814 | -0.004 | [-0.016, +0.007] |
| Disable stock-attention head 1 | 4.711 | -2.107 | [-3.180, -1.012] |
| Flatten market feature gate to uniform weights | 6.287 | -0.531 | [-1.296, +0.155] |

The principal-direction rule sets `W' = W - 0.6 u u^T W` and
`b' = b - 0.6 u u^T b` in `layers.3.ffn.3`. The unit vector `u` is the leading
PC of date-centered stock-FFN output activations over the last 60 training dates,
recomputed separately per checkpoint. It improves four of five test seeds.
The 64-neuron rule ranks outgoing columns by training activation RMS times outgoing
weight norm, then zeros the top 64 columns. It improves three of five seeds; its
random-neuron control improves all five. No advantage of targeted pruning over
random pruning is established. Parameter count and architecture remain unchanged.

On discovery seed 2, the targeted neuron edit reaches test RankIC 0.074990
versus 0.074532 for its original (the pilot reaches 0.074925).
The saved inference checkpoint is
`../runs/direct_weight_edits_controls/seed2/neurons.pt`. The principal-direction
checkpoint is `../runs/direct_weight_edits_v2/seed2/direction.pt`. These are
experimental candidates, not replacements for the original trained models.

The 142-recipe search contains 30 attention, 25 gate/neuron, 16 direction recipes
and 71 random counterparts. Shared-rule selection repeats the recipes on seeds
0 and 1, reusing seed 2's search. Later-half validation exposes severe temporal
instability in the head-ablation winner despite its gains on early validation
across all three discovery seeds. Standalone shared-direction selection retains
the unedited model because no direction helps every discovery seed's search half.

The final joint grid tests 30 temporal-QK/stock-PC combinations and 30 random-PC
counterparts per discovery seed. Requiring nonnegative improvement in all six
seed/validation-half cells selects temporal QK factor 0.8 and **PC strength zero**,
recovering the pilot rule. Both validation halves are used for this selection.
The original gate is nearly uniform on diagnostic training dates (normalized
entropy 0.9984; mean multipliers 0.861--1.183), yet forcing it to uniform hurts
test scores. No gate-saturation failure was demonstrated.

Intervals resample the same 20-date blocks jointly across seeds (5,000 replicates,
seed 0), accounting for shared test dates; they condition on the selected edits
and do not correct adaptive search, parent selection or multiple comparisons.
The positive refinements' intervals include zero. Previously inspected test dates,
short validation windows and the upstream preprocessing caveat prevent a claim
of reliable forecasting improvement or superior LLM weight reasoning.

Checks passed for the projection formula, head/gate/neuron tensor boundaries,
no-op equivalence, source tensor immutability and saved checkpoint reloads in
the main experiments. Re-evaluating all five originals reproduced their prior
four test metrics to tolerance 1e-12; source checkpoint hashes remained unchanged.
The smoke run completed all edit types on bounded dates before the full sweep.

## Retrospective validation-selected experiment

```sh
.venv/bin/python -u weight_editing/validation_selected.py --output runs/validation_selected_weight_edits_v1
```

This starts a separate selection process rather than continuing the test-selected
temporal seed-2 lineage. It scans available full-data original CSI300 checkpoints
under the root campaigns, ranking-loss runs, top-k runs, canonical controlled
reproduction, earlier baseline/reproduction and sandbox controlled runs. Available
`best_validation.pt`, `last.pt`, `threshold_selected.pt` and `selected.pt` snapshots
are eligible. Smoke/integration/limited-date and prior direct-edit checkpoints are
excluded, and numerical duplicates are recorded. Some historical top-k results
have no local checkpoint and therefore cannot enter this selection. Historical
best-validation snapshots were retained by validation IC; this search maximizes
RankIC among the snapshots that remain available, not every historical epoch.

Every parent is re-evaluated on the same 54 validation dates using its correct
dense/top-k/random/temporal architecture. The highest mean daily validation RankIC
chooses the parent without reading test results. The same 142 fixed edit recipes
and pairs/triple of structured family winners are then compared on full validation,
with the original eligible. Hidden widths are inferred from the checkpoint; the
activation diagnostics and tensor edits support widths 64, 128 and 256.
Training-derived directions use only the last 60 purged training dates. A copied
inference checkpoint and `selection.json` are written before the first test sampler
access. Only the frozen winner and parent are scored on the 611-date test split.

This fixes the new run's selection rule but cannot undo earlier test-informed
research decisions. Validation is reused extensively and has the upstream caveat;
results are retrospective validation-selected estimates, not a fresh holdout.

**v1 result (December 2, 2026).** Of 48 unique snapshots, the parent chosen was the
controlled dense width-128 seed-0 `best_validation.pt` (epoch 6, validation RankIC
0.1174). The winner among 147 candidates scaled the layer-2 head-0 value rows by 0.5
and set the feature gate to uniform (`gate_all`, factor 0). Validation RankIC rose to
0.1299. On test the edit **lowered** RankIC from 0.04610 to 0.04044 (−0.566 pp; paired
20-date block bootstrap 95% interval [−1.119, −0.016]). IC went from 0.04492 to 0.04280,
ICIR from 0.274 to 0.254 and RankICIR from 0.272 to 0.231. Two biases explain the failure:
(1) all ten top-ranked parents are early-epoch (3–6) `best_validation.pt` snapshots that
training had already selected on this validation window. They score about 0.11 on
validation, while final snapshots score about 0.05–0.07. (2) Taking the maximum of 147
edits on 54 dates over-fits validation noise. Across prior runs, this validation window
also ranks models differently from test. For example, the temporal models score 0.048 on
validation but 0.068 on test.

## Noise-aware validation-selected experiment (v2)

```sh
.venv/bin/python -u weight_editing/validation_selected_v2.py --output runs/validation_selected_weight_edits_v2
```

This rule was written after the v1 test result was seen, so it is not independent of
the test set. The protocol is saved to `protocol.json` before any evaluation:

- **Parent:** only final `last.pt` snapshots are eligible. Snapshots are grouped by
  training configuration, and groups with at least three seeds compete on mean
  validation RankIC.
- **Edits:** the same 142 fixed recipes are applied to every seed of the chosen group,
  with diagnostics recomputed per seed from the last 60 purged training dates. Random
  controls are scored but are not eligible to win. A structured recipe is eligible
  only if its paired validation RankIC gain is (a) positive on every seed, (b) positive
  in both 27-date halves, (c) above zero at the lower bound of a seed-pooled 5-date
  block bootstrap 95% interval, and (d) larger than the best random control's mean gain.
  Pairs and the triple of eligible family winners are scored under the same rule.
  If nothing is eligible, the original is kept.
- **Test:** accessed once, after `selection.json` and the per-seed checkpoints are frozen.

**v2 result (December 2, 2026).** The selected group was the controlled dense width-64
`last.pt` snapshots, seeds 0–2 (mean validation RankIC 0.0707). Nine structured
recipes passed checks (a)–(c), led by flattening the feature gate: +1.43 pp on validation,
positive on all seeds and both halves, bootstrap lower bound +0.19 pp. None passed
check (d). The best random control, which zeroes 32 random rows of the layer-2 value
projection, gained +1.72 pp. **The rule therefore kept the original weights.** Test
RankIC is unchanged at 6.667% (seed mean; IC 5.879%, ICIR 0.387, RankICIR 0.438). The
gate-flattening edit is the same type that hurt test in v1, and it was not tested here.

Takeaway: on this 54-date validation window, structured edits and random perturbations
of the same size give similar gains. Validation therefore provides no reliable evidence
that any targeted edit helps, and a validation-only procedure recommends no edit. A
longer or rolling validation period would be needed before targeted edits could be
separated from noise.

## Completed pilot

The 18-edit validation sweep selected `temporal_qk_0.8`: multiply
`layers.2.qtrans.weight` and `layers.2.ktrans.weight` by 0.8. Their temporal
dot-product logits shrink to 0.64 of their former values; the fixed recency prior
is unchanged. Validation RankIC increased from 0.052241 to 0.057897.

| Test metric | Original | Edited |
| --- | ---: | ---: |
| IC | 0.066344 | 0.067143 |
| RankIC | 0.074532 | 0.074925 |
| ICIR | 0.484038 | 0.473871 |
| RankICIR | 0.533245 | 0.518215 |

The test RankIC increase is 0.000394 (0.0394 percentage points). A paired circular
moving-block bootstrap over daily differences (20-date blocks, 5,000 replicates,
seed 0) gives a descriptive 95% percentile interval of [-0.002865, 0.003548].
This includes zero and does not account for choosing the parent from inspected
test results or validation search. No reliable improvement is established.
The edited result is one checkpoint, not a seven-seed weight-1 result.

The source checkpoint hash remained identical, untargeted tensors were unchanged,
saved/reloaded predictions agreed exactly, and positive output scaling preserved
validation RankIC. All 19 validation evaluations took approximately 14 seconds
combined on this machine (excluding data loading and test evaluation).

## Five validation-selected finalists, December 3, 2026

This separate campaign follows the requested validation-only selection with five
finalists. It does not reuse a parent chosen by test performance or impose the v2
noise-aware acceptance rule. The candidate list is fixed before any scoring:
original; all-head Q/K scales 0.8 and 1.2 in temporal and stock attention;
gate logit weight/bias scales 0.5 and 0.8; temporal and stock FFN principal
direction damping of 0.15 and 0.3; and halving the 16 highest-contribution FFN
neuron output columns in either block. This gives 13 recipes including the control.
Every edit starts independently from its parent; there is no gradient training.

The mechanistic hypotheses are to change attention concentration, moderate
market-conditioned feature selection, and reduce dominant FFN contributions.
Directions and neuron rankings use the last 60 purged training dates, recomputed
for each parent. No individual tensor element is assigned a claimed semantic
meaning; this is a manually specified, activation-informed weight-edit search.

All 48 unique eligible original snapshots were freshly evaluated on the same
54 purged validation dates, April 1--June 19, 2020. The highest validation RankIC
snapshot per run directory was eligible for the five-parent shortlist. Numerical
duplicates and smoke/limited-data checkpoints were excluded. The parents were
dense width-128 seed 0 (epoch 6), dense width-256 seed 1 (epoch 3), dense width-128
seed 1 (epoch 3), dense width-64 seed 2 (epoch 3), and ranking-weight-0.5 seed 4.
The global top five unique candidates among 65 validation evaluations were saved
with checkpoint hashes in `selection.json`. Originals were eligible, with priority
on exact ties. There was no quota per parent, so finalists share parents and are
not five independent seeds. All five selected candidates are edits.

Selection and test are different CLI stages. The selection stage never opens the
test sampler. The test stage verifies frozen protocol, source and checkpoint
hashes, records the selection hash before opening test data, and refuses smoke
selections or an output directory where testing has already started. It evaluates
only the five frozen finalists, their unedited parents, and the three fixed
canonical dense width-256 threshold-selected baseline seeds (0--2). No test
result changes the selection or triggers another candidate search.

```sh
.venv/bin/python weight_editing/check.py
.venv/bin/python -u weight_editing/validation_finalists.py select --smoke --output runs/validation_finalists_smoke_20261203
.venv/bin/python -u weight_editing/validation_finalists.py select --output runs/validation_finalists_20261203
.venv/bin/python -u weight_editing/validation_finalists.py test --output runs/validation_finalists_20261203
```

Use new output directories when reproducing. Existing trusted sampler/checkpoint
files and the existing project `.venv` are required. No downloads or retraining
are performed. Source provenance and MIT attribution are inherited from the
existing project model implementations; `original_paper/` is unchanged.

The intended target remains the supplied five-day forward-return ranking,
using the same CSI300 sampler, eight-observation/158-stock-feature and 63-market-
feature contract, stock ordering and finite-label evaluation as prior runs.
Daily cross-sectional Spearman correlations are averaged equally over 611 test
dates, July 1, 2020--December 30, 2022. No label filtering is applied to inference
inputs. The upstream validation preprocessing caveat and missing raw-data
provenance remain as documented in the [data audit](../milestone_work/verified_reproduction/reports/AUDIT.md).
No new preprocessing is fitted. This run enforces selection separation, but prior
research already inspected these test dates and validation has been reused for
historical checkpoint, parent and edit selection. It is retrospective, with
optimistic validation maxima, and cannot establish an unbiased fresh-holdout or
LLM-specific advantage. There is no portfolio or transaction-cost evaluation.

**Completed results.** Your canonical width-256 dense threshold-selected baseline
has mean test RankIC **0.06810109** across seeds 0--2 (individual results
0.07020521, 0.06319484 and 0.07090324). Fresh evaluations match the stored
baseline results within 1e-6, with small CPU floating-point differences.
The table retains validation order; it is not reordered by test performance.

| Validation rank | Parent | Edit | Validation RankIC | Test RankIC | Unedited parent test RankIC | Change vs parent |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | Dense width 128, seed 0, epoch 6 | Gate logits x0.5 | 0.120727 | 0.045271 | 0.046102 | -0.000832 |
| 2 | Dense width 128, seed 1, epoch 3 | Gate logits x0.5 | 0.119513 | 0.035088 | 0.036018 | -0.000931 |
| 3 | Dense width 256, seed 1, epoch 3 | Gate logits x0.5 | 0.119227 | 0.041605 | 0.042093 | -0.000488 |
| 4 | Dense width 128, seed 0, epoch 6 | Gate logits x0.8 | 0.118827 | 0.045806 | 0.046102 | -0.000296 |
| 5 | Dense width 128, seed 0, epoch 6 | Temporal Q/K weights x0.8 | 0.118349 | 0.045163 | 0.046102 | -0.000939 |

All five edits increased validation RankIC relative to their parents and lowered
test point estimates. All five conditional paired 95% intervals for the change
versus parent contain zero. These intervals use circular 20-date blocks, 3,000
replicates and seed 0; they condition on selection and do not correct multiple
comparisons. The early-epoch validation-selected parents themselves trail the
fixed final dense baseline on test, so most of the baseline gap precedes editing.
No improvement from this procedure is established, and no additional edits were
selected after seeing test results.

Exact metrics and the frozen selection are saved in
[`results_finalists_20261203.json`](results_finalists_20261203.json).
Local inference checkpoints are `../runs/validation_finalists_20261203/finalist1.pt`
through `finalist5.pt`; original checkpoints remain unchanged. Checks passed for
edit mathematics/boundaries/immutability, validation-only smoke selection, smoke
test-access rejection, global top-five ordering, saved-model architecture/weight
reload, source/checkpoint hashes, frozen selection, 611 aligned test dates,
daily-metric reaggregation and historical baseline agreement. Python compilation
and scoped whitespace checks passed. A repository-wide whitespace check also
encountered pre-existing generated SVG whitespace in `completed_run_comparison/`;
those unrelated user changes were left untouched.
