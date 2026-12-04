# Attention diagnostics

Two post-hoc figures from the fixed, canonical width-256 dense MASTER baseline
checkpoints for seeds 0, 1 and 2. No training or checkpoint selection is performed.
All 611 test dates (2020-07-01 through 2022-12-30), 300 stocks per date, two
inter-stock heads and eight input timesteps are included. These figures analyze
the top-100 graph **extracted from dense attention**, not the separately trained
sparse top-100 model. Attention is a learned routing weight, not a causal effect.

## Figures and measured values

- `output/attention_concentration.{png,svg,pdf}`: cumulative dense attention mass
  versus the number of highest-weight neighbors, with top-50 and top-100 labels
  and a uniform-attention reference. Shading is sample SD across three seed-level
  mean curves, not a confidence interval. Top 50 captures **42.38% ± 5.88 percentage
  points**; top 100 captures **63.13% ± 5.30 percentage points**. Uniform references
  are 16.67% and 33.33%. This indicates concentration, not near-total domination.
- `output/top100_sector_structure.{png,svg,pdf}`: directed sector mixing of the
  top 100 non-self neighbors, normalized for sector availability. Cell numbers
  are enrichment ratios; colors show their log2, centered on no enrichment (1x).
  Pooled same-sector enrichment is **0.892x**, so this analysis does not show an
  overall preference for same-sector neighbors. There is no significance claim.

For concentration, sort each softmax attention row separately, sum the largest k,
then average equally over query stocks, heads and timesteps within a date, dates
within a seed, and finally seeds. Self is eligible within k; its mean attention
mass is about 0.19%. Conditional non-self concentration is also exported: remove
the diagonal, renormalize, sort and sum, with k up to 299. Do not average attention
matrices before selecting their largest weights. Measuring post-mask top-k weights
of a k-sparse model would trivially yield 100% mass at k and is not done here.

For sector structure, select exactly 100 non-self neighbors independently per
query/head/timestep from the dense weights. Average binary edge indicators over
heads/timesteps, and sum over dates and seeds by stock identity. Each eligible
non-self pair receives expected edge count 100/(N-1) on each date under uniform
selection; sum these opportunities over the same dates/seeds. For each sector
pair, divide summed observed edges by summed expected edges. Stocks with longer
test presence contribute more exposure; this is a pooled edge statistic, not an
equal-weight mean of sector/date ratios. Both endpoints must have a classification.
This normalization accounts for date-specific universes and unequal sector sizes.

## Sector provenance and limits

The [official CSRC 2021-Q3 classification](https://www.csrc.gov.cn/csrc/c100103/c1558619/content.shtml)
was published **2021-11-10**. The PDF is downloaded unchanged into ignored `.cache/`;
its URL, checksum, parser and publication date are recorded in `sector_sources.json`.
The snapshot matches **408 of 412 stock identifiers**, covering **99.16% of selected
edges** with both endpoints classified. SH600068, SH600941, SH601868 and SZ001289
are unmatched and excluded from both observed and expected sector totals.

`industry_sectors.csv` explicitly groups official two-digit CSRC industries into
11 broad project-defined categories. These are **not GICS sectors**. For example,
Consumer includes agriculture, food, apparel, automobiles and retail; Industrials
includes electrical equipment, transport and construction. Sector grouping choices
can change the heatmap. The fixed 2021-Q3 snapshot is applied retrospectively across
the whole test period; it is **not date-by-date historical classification** and
cannot support claims about point-in-time sector membership. The labels are never
used for model inputs, training, neighbor construction or model selection.

## Rebuild and verify

Use the existing project `.venv` with the top-k dependencies (PyTorch, NumPy,
pandas, SciPy and pyqlib for trusted sampler pickles), plus Matplotlib and requests.
`pdftotext` from Poppler is needed only to regenerate the sector snapshot CSV.
Matplotlib embeds TrueType fonts in the vector PDFs; PNGs use 600 DPI.

From the repository root:

```sh
# Rebuild both figures from committed compact diagnostics; no network or training.
.venv/bin/python attention_diagnostics/plot.py
.venv/bin/python attention_diagnostics/check.py
# Regenerate compact diagnostics from local ignored test data/checkpoints.
.venv/bin/python attention_diagnostics/extract.py
# Download and parse the official source (reuses ignored cached PDF when present).
.venv/bin/python attention_diagnostics/fetch_sectors.py
# Small extraction check, explicitly marked partial and kept out of paper outputs.
.venv/bin/python attention_diagnostics/extract.py --max-dates 2 \
  --output attention_diagnostics/.cache/smoke
```

Extraction verifies the reconstructed pre-dropout weights against hooks on the
actual model's dropout inputs for the first date of each seed. The smoke run and
full-run mathematical checks passed: uniform and point-mass concentration,
monotonic curves, normalization, unique seed/k rows, zero self-edges, exactly 100
neighbors per query, matched random exposure and sector enrichment arithmetic.
Both exported PDFs are rendered and visually inspected before handoff.

## Inventory

- `extract.py`: loads fixed dense checkpoints, reconstructs and validates attention,
  and produces compact per-seed/per-date concentration and directed graph summaries.
- `fetch_sectors.py`: downloads the official snapshot and parses its two-digit
  industry codes and stock identifiers using Poppler; filters to test identifiers.
- `plot.py`: rebuilds both publication figures, numerical summaries, captions and
  figure-input hashes from the compact local snapshots.
- `check.py`: synthetic concentration tests and mathematical checks of saved outputs.
- `stock_industries.csv`: official source classifications and names for test stock
  identifiers; blanks mean unmatched. Names are those in the 2021-Q3 snapshot.
- `industry_sectors.csv`: explicit two-digit-industry to broad-sector mapping.
- `sector_sources.json`: official source URL, publication/snapshot dates, source PDF
  checksum, retrieval timestamp, parsing method and limitations.
- `output/`: regenerated PNG/SVG/PDF figures; `seed_concentration.csv` contains 900
  seed/k rows; `daily_highlights.csv` retains date/seed values at k=1,50,100,300;
  `concentration_summary.csv` contains means and sample SD; `neighbor_counts.npz`
  stores stock IDs and observed/random-expected directed counts; `sector_enrichment.csv`
  contains raw sector counts and enrichment ratios; `stock_sector_mapping.csv`
  makes classifications auditable; `sector_summary.json` records coverage and
  same-sector enrichment; `captions.txt` supplies full methods/limitations;
  `provenance.json` records checkpoint/data/code hashes and model/data versions;
  `figure_sources.json` records plot-input/code hashes.
- `.gitignore`: excludes downloaded source PDFs, unsuccessful live-source attempts,
  plotting caches, smoke artifacts and bytecode under `.cache/`.
- `README.md`: definitions, measured results, source limitations and commands.

The architecture is reused from `top k/src/model.py`, the project's MIT-licensed
adaptation of Li et al., *MASTER*, AAAI 2024, upstream revision
`de8f58557096abde4216a701b35fc4368158d111`; see `top k/THIRD_PARTY_MASTER_LICENSE`.
No new research implementation was imported. The original paper and reference
checkout remain unchanged. Dataset provenance and preprocessing caveats remain
those documented in the canonical verified reproduction.

## Direct dense versus trained top-100 comparison

`compare_dense.py` adds a three-panel comparison of **actual separately trained
models**: dense MSE control, trained top-100, and Top-100 minus Dense in percentage
points. It uses the project's released seed-0 checkpoints, not the three canonical
dense checkpoints used above. The release supplies only seed 0; later top-100
checkpoints are not present locally. This is a single-seed descriptive comparison,
with no seed SD or significance claim. Differences combine learning and masking;
they do not isolate the causal effect of applying a mask to fixed dense weights.

Both models use width 256, the same seed, features, learning rate, head counts,
epoch budget, MSE stopping threshold and train/validation file hashes and dates.
The dense control stopped at epoch 26 and top-100 at epoch 25. The downloaded
checkpoint hashes are checked against the release manifest. Test data is checked
against both seed-0 records in `top k/results_provenance.json`. Model selection
is fixed before analysis; no training or new forecast-metric comparison is run.

For each query/head/timestep, take its **actual normalized model attention**,
remove the diagonal, exclude unclassified destination stocks and renormalize.
Average over heads/timesteps; pool the resulting per-query sector masses over
query-stock/date exposures within each source sector. Every row sums to 100%.
Unclassified source stocks are also excluded. The sparse model's original k=100
includes self when selected; excluding self afterward leaves 99 or 100 possible
cross-stock neighbors. No random-neighbor baseline is used in this comparison.
The first two panels share a percentage scale. The third uses a symmetric
signed scale in percentage points, with positive values meaning more attention
mass in the trained top-100 model. Fixed CSRC 2021-Q3 classifications and broad
project grouping retain all limitations described above.

The largest absolute sector-pair change is **0.801 percentage points**. Pooled
same-sector mass is **13.75% for dense** and **13.41% for top-100**, a difference
of **-0.34 percentage points**. These descriptive results do not establish
multi-seed equivalence or a forecasting benefit. About 99.6% and 99.5% of peer
attention mass from classified queries goes to classified destinations before
conditioning, respectively; self mass is about 0.24% and 0.17%.

```sh
# Rebuild the direct comparison from its saved compressed daily sufficient statistics.
.venv/bin/python attention_diagnostics/compare_dense.py
.venv/bin/python attention_diagnostics/check.py
# Re-extract with saved local checkpoints (no training).
.venv/bin/python attention_diagnostics/compare_dense.py --extract
# If checkpoints are absent, download this project's trusted public release assets.
.venv/bin/python attention_diagnostics/compare_dense.py --extract --download
# Two-date smoke; results explicitly marked partial and excluded from paper export.
.venv/bin/python attention_diagnostics/compare_dense.py --extract --max-dates 2 \
  --output attention_diagnostics/.cache/dense_smoke
```

Additional inventory:

- `compare_dense.py`: release download/checksum verification, matched-protocol
  checks, actual masked/dense attention extraction, conditional sector-mass
  aggregation, three-panel figure builder and provenance/caption exports.
- `output/dense_vs_top100_sector_mass.{png,svg,pdf}`: direct three-panel comparison with panel labels and no overall title;
  600-DPI raster and vector exports with embedded fonts in PDF.
- `output/dense_comparison_daily.csv.gz`: compressed per-date/model/sector-pair
  attention-mass sums and query exposure counts; sufficient to rebuild all panels.
- `output/dense_comparison_mass.csv`: pooled mass sums, query exposures and
  full-precision row-conditional mass fractions for both models.
- `output/dense_comparison_change_pp.csv`: full-precision Top-100 minus Dense
  matrix, in percentage points.
- `output/dense_comparison_sources.json`: checkpoint URLs/hashes, selected epochs,
  matched settings, data/code/classification hashes, versions, coverage and limits.
- `output/dense_comparison_figure_sources.json`: builder and figure-input hashes.
- `output/dense_comparison_caption.txt`: complete methods and caveats for the paper.
- `.cache/checkpoints/` (ignored): two full 9-MB trusted checkpoints and their
  manifest, downloaded from the
  [project's seed-0 release](https://github.com/David-M-Johnson/deep_learning_final_project/releases/tag/csi300-seed0-checkpoints-v1).
  They remain outside Git and are never modified.

The extraction smoke check passed against hooks on each actual model. Mathematical
checks verify conditional sector sums, missing-sector/self exclusion, row sums,
difference arithmetic, source hashes and full test-date coverage. The final PDF
is rendered for visual review before delivery.

Standalone difference panel (no title):

```sh
.venv/bin/python attention_diagnostics/compare_dense.py --difference-only
```

- `output/top100_minus_dense.png`: 600-DPI standalone sector-mass difference heatmap; positive values mean more attention mass in trained top-100, in percentage points.
- `output/top100_minus_dense_sources.json`: standalone builder and input-matrix hashes.

Restored original top-100 versus random-100 figure:

- `output/top100_vs_random100.png`: separate copy of the original sector-enrichment image, comparing the dense baseline's 100 highest-weight non-self neighbors with the analytic expectation for 100 uniformly random non-self neighbors. It uses the three canonical dense seeds; it does not compare two separately trained models. Values are observed/expected edge-count ratios, not percentage-point differences.

Rebuild both this copy and the title-free paper version:

```sh
.venv/bin/python attention_diagnostics/plot.py
```

- `output/top100_vs_random100_no_title.png`: 600-DPI version of the original top-100 versus random-100 sector-enrichment heatmap with the overall title removed and all three axis titles enlarged to 15 pt (“Query stock sector”, “Key stock sector” and colorbar); the colorbar label reads “Observed / expected edges” with 14-pt label padding; same values, normalization, tick labels and color scale.

## Weighted top-100 sector allocation

`weighted_sectors.py` creates a separate, title-free PNG while preserving the
older count-based figures. It uses the same three canonical dense checkpoints,
611 test dates, two heads, eight input timesteps, k=100 non-self neighbors and
retrospective CSRC classification as the original diagnostic.

Each query/head/timestep selects its 100 strongest non-self keys from dense
softmax weights, excludes unclassified keys, then renormalizes the remaining
weights to sum to 1. Sum those weights by key sector. Average heads/timesteps,
pool query-stock/date exposures within each query sector, and average the three
seed-level matrices. Unclassified query stocks are excluded. Consequently,
**each numerical row is a probability allocation summing to 1**.

The **numbers and colors represent different quantities**: cell numbers are
weight shares; colors show share / uniform-random expected share. The expected
share is the fraction of eligible classified non-self key stocks belonging to
that sector, recomputed each date and query before pooling. This is uniform
allocation over stocks, equivalently sector availability under uniformly selected,
equally weighted keys. It is **not** random key sampling with the original learned
weights retained. The logarithmic diverging color scale is centered at ratio 1,
so neutral means random-level allocation, red above and blue below. Retaining
learned weights on randomly sampled keys would define a different baseline.

The displayed fractions are rounded to three decimal places with the largest-
remainder method, so displayed rows also sum to 1.000. Use the full-precision
CSV for calculations; rounding does not affect colors. Sample SD across seeds
is provided in the summary, but the figure does not display significance tests.

```sh
# Rebuild from compact per-seed statistics; no training or network.
.venv/bin/python attention_diagnostics/weighted_sectors.py
# Re-extract actual weights from the fixed local checkpoints.
.venv/bin/python attention_diagnostics/weighted_sectors.py --extract
# Small extraction check, marked partial.
.venv/bin/python attention_diagnostics/weighted_sectors.py --extract --max-dates 2 \
  --output attention_diagnostics/.cache/weighted_smoke
.venv/bin/python attention_diagnostics/check.py
```

Additional inventory:

- `weighted_sectors.py`: extracts top-100 softmax-weight allocations, constructs
  date-specific uniform-sector expectations, and draws the separate weighted PNG.
- `output/top100_weighted_sectors_vs_random.png`: 600-DPI title-free figure with
  enlarged query/key/colorbar titles; numerical rows sum to 1, neutral color is random.
- `output/top100_weighted_sector_seeds.csv`: per-seed sector mass sums, exposures,
  normalized weight shares and expected shares at full precision.
- `output/top100_weighted_sector_summary.csv`: mean weight shares, sample SD across
  seeds, expected shares, enrichment and seed counts for all sector pairs.
- `output/top100_weighted_sector_display.csv`: row-preserving rounded cell labels.
- `output/top100_weighted_sector_sources.json`: extraction code/input/checkpoint
  hashes, data dates/hash, aggregation definition, versions and baseline semantics.
- `output/top100_weighted_sector_figure_sources.json`: figure builder/input hashes.
- `output/top100_weighted_sector_caption.txt`: methods, rounding and interpretation.
