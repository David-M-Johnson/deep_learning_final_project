# Completed experiment comparison

Width-256 CSI300 test metrics, averaged equally across completed seeds for each
method. Bars and black marks show means; white circles show seed observations.
Counts differ and these are exploratory results, not evidence of significance.
Dense reproduction is the canonical verified three-seed study. Top-100 and
top-150 have four completed seeds; top-10 and top-50 have one each. Ranking loss at weight 0.1
and temporal recency include five completed seeds each. Their seed-4 runs
were added from local artifacts after verifying identical CSI300 train,
validation, and test file hashes and the same 611 test dates. Ranking loss at weight 0.5 is a separate four-seed row (seeds 0–3),
using the same dataset hashes and 611 test dates. Its objective is
MSE + 0.5 × mean pairwise logistic loss; stopping still uses the MSE component.
The explicit source list in `plot.py` uses `ranking loss/runs/rank05_seeds01/seed{0,1,2}`
and `ranking loss/runs/pairwise_weight_0_5_seeds3_4/seed3`. The grouped 0–2 campaign
is used consistently; standalone seed-1/2 reruns (including `seed1_final`) are
excluded without selecting by scores. Both seed-4 attempts lack completed test
results and are excluded. Weight 0.5 mean RankIC is 0.0669, with sample SD 0.0049;
Weight 1.0 includes all seven completed seeds 1–7 (no completed seed 0), from
`ranking loss/runs/pairwise_weight_1_seeds1_2/seed{1,2}` and
`ranking loss/runs/pairwise_weight_1_seeds3_7/seed{3,4,5,6,7}`. Refresh verifies
the same train/validation hashes and test coverage as for weight 0.5. Its mean
RankIC is 0.0678 with sample SD 0.0052. These unequal-seed comparisons do not
establish an improvement. The source snapshot retains the historical Dense control
for provenance, but it is omitted from the plotted comparison and averages.
Incomplete runs and smoke results are excluded. TensorFlow has no completed test
evaluation and is excluded.

From repository root:

```sh
.venv/bin/python completed_run_comparison/plot.py
# Refresh from currently completed local runs, then regenerate:
.venv/bin/python completed_run_comparison/plot.py --refresh
# Build focused RankIC comparisons from the committed snapshot:
.venv/bin/python completed_run_comparison/build_rankic_variants.py
```

The default rebuild uses the committed snapshot without needing ignored runs.
Refresh requires local campaign artifacts and the verified reproduction results;
it includes completed full runs in the original weight-0.1 and temporal campaigns,
plus the explicit weight-0.5 and weight-1.0 source lists. Refresh checks their data hashes,
test dates, full-run configuration and unique method/seed pairs.
Matplotlib, pandas and NumPy are required. No model training is started.

Inventory:

- `plot.py`: snapshots completed results, distinguishes ranking weights 0.1/0.5/1.0, and draws the four-metric figure, a RankIC-only presentation figure, and its LaTeX-style table.
- `build_rankic_variants.py`: draws focused RankIC comparisons for all top-k methods, ranking loss, and temporal recency against dense reproduction, as dots on zoomed linear axes, with mean ± sample SD labels and whiskers.
- `completed_metrics.csv`: per-method/per-seed test values at capture time.
- `summary_uncertainty.csv`: table-ready numeric export for all plotted methods and all four metrics: mean, sample SD (`ddof=1`), SEM (`SD / sqrt(n)`), seed count and seed IDs. Blank SD/SEM means unavailable for n=1; uncertainty is across training seeds, not across test dates or a confidence interval.
- `comparison_all_metrics_table.tex`: reusable all-metric LaTeX table of mean ± sample SD; requires `booktabs`.
- `averages.csv`: means and population standard deviations across completed seeds.
- `sources.json`: capture time, input SHA256 hashes and interpretation limits.
- `comparison.png`, `comparison.svg`: raster and vector comparison figures, including top-150.
- `comparison_rankic.png`, `comparison_rankic.svg`, `comparison_rankic.pdf`: compact two-column paper figure (7.1 × 2.75-inch design canvas, tightly cropped with 0.08-inch padding; 600-DPI PNG and vector SVG/PDF with embedded TrueType fonts in PDF), a Computer Modern forest plot with aligned Method, Seeds, and Mean ± SD columns (Top-10 and Top-50 omitted), ordered by descending mean, with family-colored mean dots and sample-SD whiskers (top-k blue, ranking orange, temporal green, dense gray), a zoomed linear axis (0.055–0.08), black borders on all four sides, and three labeled x ticks (0.06, 0.07, 0.08); no checkpoint reference, footer caption, individual seed points, legend, or title. A single-seed method has no SD estimate. Whiskers describe seed variability, not confidence intervals. Focused plots use the same axis range, except top-k uses 0.05–0.08 to retain Top-10.
- `comparison_rankic_table.png`: Computer Modern table image of RankIC means and sample SD across seeds.
- `comparison_rankic_table.tex`: reusable LaTeX tabular source; requires `booktabs`.
- `comparison_rankic_topk.png` / `.svg`: dense reproduction compared with Top-10, Top-50, Top-100 and Top-150.
- `comparison_rankic_ranking.png` / `.svg`: dense reproduction compared with the completed ranking-loss results at weights 0.1, 0.5 and 1.0 in the snapshot.
- `comparison_rankic_temporal.png` / `.svg`: dense reproduction compared with the completed temporal-recency results in the snapshot.
- `README.md`: interpretation, inventory and regeneration commands.
- `.gitignore`: excludes plotting caches and bytecode.

For LaTeX tables, use `summary_uncertainty.csv` or the supplied `.tex` files.
The older `averages.csv` uses population SD (`ddof=0`), which differs from the
sample SD shown in the figures and table exports. `completed_metrics.csv` contains
all per-seed inputs, including the historical Dense control excluded from plots.
