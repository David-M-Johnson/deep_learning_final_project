# S&P 500 vs. CSI 300 validation figure

This folder is a self-contained, portable package for the comparison figure.
All source data are copied into `data/`; the script reads those local files and
writes the figure and its provenance into `output/`. It does not depend on the
original research project directory.

## Contents

- `data/chinese_validation_comparison.json` — three-seed CSI 300 validation summary.
- `data/sp500_development_summary.json` — S&P 500 development experiment summary.
- `plot_comparison.py` — validates source observations, plots individual observations to the left of mean lines with vertical sample-SD error bars, and records input hashes and uncertainty definitions.
- `caption.txt` — generated caption, synchronized with `output/caption.txt`.
- `.gitignore` — includes the two small input summaries and excludes plotting caches.
- `README.md` — input inventory, regeneration commands and interpretation.
- `BASELINE_DIAGNOSTIC.md` — audited arithmetic for the recorded ridge/dense development comparison, limitations, and inputs needed for a fresh matched baseline run.
- `output/sp500_vs_csi300_validation.pdf` — vector figure for publication/import.
- `output/sp500_vs_csi300_validation.png` — 400 dpi raster export.
- `output/caption.txt` — suggested figure caption.
- `output/figure_sources.json` — plotted values, local input paths, hashes, and limitations.

## Regenerate

Requires Python 3.10+ and `matplotlib` and `numpy`:

```sh
python -m pip install matplotlib numpy
python SnP_attempt/plot_comparison.py
```

The script uses Matplotlib's bundled Computer Modern Roman font (`cmr10.ttf`),
so no system LaTeX installation is needed. The command above runs from the repository root. Alternatively run `python plot_comparison.py` from this folder or invoke it
by path; outputs are always written to `output/` beside the script.

## Interpretation

The CSI 300 values are three seed results for width 128 at checkpoints selected
by validation IC. The S&P values are validation RankIC means for three folds,
each averaged across two completed seeds. These are descriptive results from
different markets and protocols, not a matched experiment or portfolio-return
comparison. See `output/caption.txt` for the complete caption.

Vertical error bars are mean ± one sample SD (`ddof=1`) of the three plotted
observations: training seeds for CSI 300 and fold means for S&P 500. They are
not SEM or confidence intervals, and the two series represent different sources
of variation. Numerical means, SDs and counts are saved in `output/figure_sources.json`.
