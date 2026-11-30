# Slide-ready architecture diagrams

`master_architectures.pdf` contains four concise 16:9 vector slides: a compact
dense MASTER overview with a vertical flow followed by one-slide summaries of the top-k, ranking-loss,
and temporal-recency changes. The variant slides show only the change from the
base model. PNG versions can be inserted directly into presentation software.
These depict the implemented CSI300 model variants, not measured improvements.

`05_data_format.png` and `05_data_format.pdf` show the verified CSI300 sampler
layout for a single stock window and clarify that the future label is not an
inference input. Column names for the individual stock and market features are
not preserved in the supplied pickles, so the graphic groups them without
inventing names. Regenerate with `.venv/bin/python misc_artifacts/build_data_format.py`.

Regenerate from repository root:

```sh
.venv/bin/python misc_artifacts/build_architectures.py
```

Requires Matplotlib; no LaTeX installation is needed. PDF text and diagrams
remain vector graphics. Source details were checked against:

- `milestone_work/verified_reproduction/vendor/master.py`: base architecture.
- `top k/src/model.py`: per-head/time top-k masks and self-edge convention.
- `ranking loss/ranking_experiment/loss.py`: pairwise logistic objective.
- `temporal_attention/model.py`: four-observation half-life key-age bias.

Research attribution: Tong Li et al., MASTER, AAAI 2024, arXiv:2312.15235;
SJTU-DMTai/MASTER revision de8f58557096abde4216a701b35fc4368158d111, MIT.

Inventory:

- `README.md`: slide descriptions, sources, regeneration and inventory.
- `build_architectures.py`: reproducible four-slide PDF and PNG builder; uses a vertical base-model flow.
- `build_data_format.py`: reproducible data-layout image and PDF builder.
- `master_architectures.pdf`: presentation-ready vector architecture slides.
- `01_base.png`: dense MASTER slide.
- `02_top_k.png`: top-k attention slide.
- `03_ranking_loss.png`: ranking objective slide.
- `04_temporal_recency.png`: soft recency slide.
- `05_data_format.png`: verified model data-layout slide.
- `05_data_format.pdf`: vector version of the data-layout slide.
- `.gitignore`: excludes plotting caches and bytecode.
