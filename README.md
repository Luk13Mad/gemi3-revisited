# Gemi3 (v2)

Pure-Python mean-field Variational Bayes (CAVI) framework for 3-way combinatorial CRISPR screens, inspired by [GEMINI](https://pmc.ncbi.nlm.nih.gov/articles/PMC6624979/).

## Models

All three models operate on dense integer index arrays (`Gemi3.data.ScreenData`), use exact second moments ($\mathbb{E}[\theta^2] = m^2 + \Lambda^{-1}$), update per-sample noise precision $\tau_l$ from fixed Gamma priors, and converge using the exact **ELBO** (monotonically non-decreasing under sequential Gauss-Seidel CAVI):

- **`ModelA`** (fixed GEMINI-style 3-way): 1-way gene/guide effects + 3-way interaction effects.
- **`ModelB`** (hierarchical 1-way + 2-way + 3-way): adds explicit pairwise interaction terms so strong 2-way hits don't masquerade as 3-way synergy. Supports `empirical_bayes=True` and `saturation_floor=<float>`.
- **`ModelC`** (hierarchical collapsed spike-and-slab): uses the coupled Carbonetto–Stephens (`varbvs`) point-mass spike-and-slab prior on `s2`/`s3` with Empirical Bayes updates for both $\pi$ and $\tau_{\text{slab}}$, outputting calibrated `pip` / `lfdr`. Also supports `pool_samples=True` (pan-cell-line + cell-line-specific decomposition) and `student_t_df=5.0` (outlier-robust heavy-tailed noise).

Constructs containing non-targeting controls (`NC1`, `NC2`, ...) are retained automatically via active masks so 0-way, 1-way, 2-way, and 3-way constructs all inform the fit together.

## Quick start

See **[USAGE_GUIDE.md](USAGE_GUIDE.md)** for a complete guide (for both researchers and AI agents) on formatting your own 3-way CRISPR screen, choosing between `ModelB` and `ModelC`, running QC checks, and interpreting `pip` / `pan_pip` / one-sided FDRs.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/python benchmark.py
```

## Validation & Results

See [Gemi3_validation.ipynb](Gemi3_validation.ipynb) for full mathematical derivations, figures, and side-by-side comparisons against published hits across:
- **Planted-truth synthetic screens** (`ModelC`: `TP=3, FP=0, FN=0`, `ELBO +1,253.6`)
- **Kuzmin et al. (2018, *Science*)** yeast trigenic SGA (`ModelB`: $\rho = +0.795$, `97.3%` sign accuracy; `ModelC`: `ELBO +5,066.9`, 105 hits with `PIP > 0.5`)
- **`in4mer` / *Inzolia* Cas12a (2024/2025)** across 5 human cancer cell lines (`ModelC` recovers `HRAS/KRAS/NRAS`, `CDK1/2/3`, `HSPA4/4L/HSPH1`, `VDAC1/2/3`; pooled `ModelC + t5` surfaces pan-cell-line `VDAC1/2/3`, `PTP4A1/2/3`, `PRDX1/2/4`, `ORMDL1/2/3` at `pan_pip > 0.99`)
- **Zhou et al. (2020, *Cell Reports*, PMID:32783942)** `OVCAR8-ADR` single-cell-line screen + lethality-ceiling diagnostic

## Layout

- `Gemi3/data.py` — `ScreenData` integer encoder + `load_zhou_2020()`, `load_in4mer()`, `load_kuzmin_2018()`
- `Gemi3/models.py` — `PriorConfig`, `FitResult`, `ModelA`, `ModelB`, `ModelC`
- `Gemi3/scoring.py` — posterior z-scores, two-sided & one-sided (`fdr_lethality`, `fdr_recovery`) BH-FDR, `pip`/`lfdr`, and `pan_effect`/`pan_pip`
- `Gemi3/synthetic.py` — planted-truth 3-way CRISPR screen generator
- `tests/test_gemi3.py` — 11 tests covering ELBO monotonicity, recovery, confounding, outliers, NaNs, and real datasets
- `Gemi3_validation.ipynb` — full bioinformatics validation notebook with embedded plots
- `benchmark.py` — CLI benchmark script
- `example_run/` — Zhou et al. (2020) `OVCAR8-ADR` LFC table and guide map
- `.github/workflows/build_wheels.yml` — runs `pytest` and builds a downloadable universal `.whl` artifact via `actions/upload-artifact@v4`
