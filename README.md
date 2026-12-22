# Gemi3 (v2)

Pure-Python mean-field Variational Bayes (CAVI) framework for 3-way combinatorial CRISPR screens, inspired by [GEMINI](https://pmc.ncbi.nlm.nih.gov/articles/PMC6624979/).

## Models

Both models operate on dense integer index arrays (`Gemi3.data.ScreenData`), use exact second moments ($\mathbb{E}[\theta^2] = \mu^2 + \tau^{-1}$), update per-sample noise precision $\tau_l$ from fixed Gamma priors, and converge using the exact **ELBO** (guaranteed monotonically non-decreasing under sequential Gauss-Seidel updates):

- **`ModelA`** (fixed GEMINI-style 3-way): 1-way gene/guide effects + 3-way interaction effects.
- **`ModelB`** (hierarchical 1-way + 2-way + 3-way): adds explicit pairwise interaction terms so strong 2-way hits don't masquerade as 3-way synergy. Supports `empirical_bayes=True` and `saturation_floor=<float>`.
- **`ModelC`** (hierarchical spike-and-slab): replaces the single Gaussian prior on `s2`/`s3` with a continuous two-component spike-and-slab prior, outputting calibrated posterior inclusion probabilities (`pip`) and local FDRs (`lfdr`).

Constructs containing non-targeting controls (`NC1`, `NC2`, ...) are retained automatically via active masks so 0-way, 1-way, 2-way, and 3-way constructs all inform the fit together.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/python benchmark.py
```

## Layout

- `Gemi3/data.py` — `ScreenData` integer encoder + `load_zhou_2020()`
- `Gemi3/models.py` — `PriorConfig`, `FitResult`, `ModelA`, `ModelB`
- `Gemi3/scoring.py` — posterior z-scores, two-sided p-values, and BH-FDR
- `Gemi3/synthetic.py` — planted-truth 3-way CRISPR screen generator
- `tests/test_gemi3.py` — ELBO monotonicity, recovery, confounding, NaN, and Zhou 2020 tests
- `benchmark.py` — side-by-side Model A vs Model B comparison
- `example_run/` — Zhou et al. (2020, PMID:32783942) OVCAR8-ADR LFC table and guide map
