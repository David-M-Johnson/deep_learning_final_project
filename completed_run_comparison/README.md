# Completed experiment comparison

Width-256 CSI300 test metrics, averaged equally across completed seeds for each
method. Bars and black marks show means; white circles show seed observations.
Counts differ and these are exploratory results, not evidence of significance.
Dense reproduction is the canonical verified three-seed study. The source
snapshot retains the historical Dense control for provenance, but it is omitted
from the plotted comparison and averages.
Ranking seed 0 is taken once from the new campaign. Incomplete runs and smoke
results are excluded. TensorFlow has no completed test evaluation and is excluded.

From repository root:

```sh
.venv/bin/python completed_run_comparison/plot.py
# Refresh from currently completed local runs, then regenerate:
.venv/bin/python completed_run_comparison/plot.py --refresh
```

The default rebuild uses the committed snapshot without needing ignored runs.
Refresh requires local campaign artifacts and the verified reproduction results.
Matplotlib, pandas and NumPy are required. No model training is started.

Inventory:

- `plot.py`: snapshots completed results and draws all four metric panels.
- `completed_metrics.csv`: per-method/per-seed test values at capture time.
- `averages.csv`: means and population standard deviations across completed seeds.
- `sources.json`: capture time, input SHA256 hashes and interpretation limits.
- `comparison.png`, `comparison.svg`: raster and vector comparison figures.
- `README.md`: interpretation, inventory and regeneration commands.
- `.gitignore`: excludes plotting caches and bytecode.
