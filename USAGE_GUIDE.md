# Gemi3 User & Agent Guide: Analyzing Your Own 3-Way CRISPR Screen

This guide is designed for both **bioinformaticians / wet-lab researchers** and **AI coding agents** running `Gemi3` on a new 3-way combinatorial CRISPR screen.

---

## 1. Input Data Format

`Gemi3` expects **log$_2$ fold-change (LFC)** values (late timepoint / drug-treated minus early timepoint / plasmid) and a **guide-to-gene mapping**.

### A. LFC Table (`pandas.DataFrame` or TSV/CSV)
- **Index:** three guide IDs joined by a delimiter (default `";"`), e.g. `gRNA1;gRNA2;gRNA3`.
- **Columns:** one column per cell line / biological condition (e.g. `A549`, `K562`, `MelJuso`). Replicates should be averaged per condition *or* passed as separate columns if you want `pool_samples=True` to borrow strength across them.
- **Missing values:** `NaN` entries are supported natively and masked out during inference.

```text
construct              A549    K562    MelJuso
NC1_g1;NC1_g1;NC2_g1   0.02   -0.01    0.04
GENE1_g1;NC1_g1;NC2_g1 -0.45  -0.31   -0.52
GENE1_g1;GENE2_g1;NC1_g1 -1.10 -0.85  -1.20
GENE1_g1;GENE2_g1;GENE3_g1 -2.40 -1.95 -2.60
```

### B. Guide-to-Gene Map (`dict[str, str]`)
Maps every guide ID appearing in the index to its target gene symbol (or a non-targeting control label such as `"NC1"`, `"NC2"`, `"AAVS1"`, `"Intergenic"`).

### C. Why Non-Targeting Controls (NC) Matter
Do **not** filter out NC constructs before passing data to `ScreenData.from_tables(...)`. `Gemi3` uses active masks so that:
- `(NC, NC, NC)` anchors baseline noise precision $\tau_l$,
- `(A, NC, NC)` anchors 1-way single-gene effects $y_{A,l}$,
- `(A, B, NC)` anchors 2-way pairwise interactions $s^{(2)}_{AB,l}$,
- `(A, B, C)` isolates the **excess** 3-way interaction $s^{(3)}_{ABC,l}$.

Constructs targeting the same non-NC gene more than once (e.g., `(A, A, B)`) are dropped automatically (`drop_same_gene=True`) so every active index within a row is distinct.

> **Custom / array-based libraries (like Cas12a `in4mer`):** If your constructs are multi-guide arrays keyed by gene sets rather than `(g1;g2;g3)` barcodes, see `load_in4mer()` in `Gemi3/data.py` for how to construct a `ScreenData` object directly.

---

## 2. Minimal End-to-End Example

```python
import pandas as pd
from Gemi3 import ModelC, ScreenData, score_interactions
from Gemi3.models import PriorConfig

# 1. Load LFC matrix (index = "g1;g2;g3", columns = samples/cell lines)
lfc_df = pd.read_csv("my_screen_lfc.tsv", sep="\t", index_col=0)
map_df = pd.read_csv("my_guide_map.csv")  # columns: guide, gene
guide_to_gene = dict(zip(map_df["guide"], map_df["gene"]))

# 2. Encode into integer-indexed ScreenData
data = ScreenData.from_tables(
    lfc_df=lfc_df,
    guide_to_gene=guide_to_gene,
    nc_genes=["NC1", "NC2"],  # list all non-targeting / safe-harbor control gene names
)

# 3. Fit ModelC (recommended default for hit discovery)
priors = PriorConfig(tau_y=2.0, tau_slab=1.0, pi_s2=0.05, pi_s3=0.02)
fit = ModelC(
    data,
    priors=priors,
    fit_efficacy=(data.n_samples >= 2),  # disable for single-sample screens
    empirical_bayes=True,
    pool_samples=(data.n_samples >= 2),  # borrow strength across cell lines
    student_t_df=5.0,                    # robust to outlier guides / PCR jackpots
).fit(max_iter=100, tol=1e-4)

# 4. Score 3-way interactions
scores = score_interactions(data, fit)

# High-confidence synthetic lethality hits (per cell line)
lethality_hits = scores[(scores["pip"] > 0.5) & (scores["effect"] < 0)].sort_values("pip", ascending=False)
print(lethality_hits[["triple", "sample", "effect", "pip", "lfdr", "fdr_lethality"]].head(20))

# Conserved pan-cell-line lethality hits (when n_samples >= 2 and pool_samples=True)
if "pan_pip" in scores.columns:
    pan_hits = (
        scores.drop_duplicates("triple")
        .query("pan_pip > 0.5 and pan_effect < 0")
        .sort_values("pan_pip", ascending=False)
    )
    print(pan_hits[["triple", "pan_effect", "pan_pip", "pan_lfdr"]].head(20))
```

---

## 3. Model & Flag Decision Guide

| Your Screen Setup | Recommended Model & Flags | Why |
|---|---|---|
| **Multi-cell-line screen ($L \ge 2$), looking for conserved hits** | `ModelC(..., fit_efficacy=True, empirical_bayes=True, pool_samples=True, student_t_df=5.0)` | Pools power across cell lines (`pan_pip`), separates 2-way from 3-way, and downweights outlier guides. |
| **Multi-cell-line screen ($L \ge 2$), looking for lineage-specific hits** | `ModelC(..., fit_efficacy=True, empirical_bayes=True, pool_samples=False)` | Reports crisp per-cell-line `pip` without pulling lineage-specific effects toward a pan-sample mean. |
| **Single cell line ($L = 1$)** | `ModelC(..., fit_efficacy=False, empirical_bayes=True)` **and** `ModelB(..., fit_efficacy=False)` | Guide efficacy $x, r$ is unidentifiable from 1 sample; setting `fit_efficacy=False` avoids degeneracy. |
| **Continuous effect-size estimation / ranking all triples** | `ModelB(..., empirical_bayes=False)` | Keeps weak/moderate effects un-shrunk (highest Spearman $\rho$ against continuous interaction scores like Kuzmin $\tau$). |
| **Strong essential-gene dropout saturation** | Add `saturation_floor=-2.0` (set near the 1st percentile of observed LFCs) | Prevents lethal combinations hitting the assay floor from producing spurious positive "recovery" calls. |
| **Baseline comparison (no 2-way terms)** | `ModelA` | Use only as an ablation baseline to see how much 2-way confounding leaks into 3-way calls. |

---

## 4. Interpreting Output Columns (`score_interactions`)

| Column | Meaning |
|---|---|
| `triple` | Sorted gene triple `"G1;G2;G3"` |
| `sample` | Cell line / condition name |
| `effect` | Posterior mean 3-way interaction $\hat{s}_3$ (`< 0` = synthetic lethality, `> 0` = buffering / recovery) |
| `sd`, `z` | Posterior standard deviation and Wald $z$-score (`effect / sd`) |
| `p_value`, `fdr` | Two-sided normal p-value and Benjamini–Hochberg FDR |
| `fdr_lethality`, `fdr_recovery` | One-sided BH-FDR for synthetic lethality (`effect < 0`) and recovery (`effect > 0`) separately |
| `pip`, `lfdr` | *(ModelC)* Posterior Inclusion Probability $P(z=1 \mid D)$ and local FDR (`1 - pip`). Prefer `pip > 0.5` (or `> 0.8` for strict calls) over Wald `fdr` when using `ModelC`. |
| `pan_effect`, `pan_pip`, `pan_lfdr` | *(When `pool_samples=True` & $L \ge 2$)* Shared pan-cell-line effect and PIP across all samples. |
| `sum_1way`, `sum_2way`, `max_abs_2way` | Sum of single-gene effects and pairwise effects for the triple — use to check whether a triple is confounded by essential genes or dominant pairs. |

---

## 5. Mandatory QC Checklist Before Trusting Hits

1. **Check ELBO convergence:**
   ```python
   import numpy as np
   diffs = np.diff(fit.elbo_history)
   assert np.all(diffs >= -1e-5), f"ELBO decreased: {diffs.min()}"
   ```
   *(Monotonicity is guaranteed for all linear/Student-$t$ fits; small non-monotonicity can occur only when `saturation_floor` is enabled because of Gauss-Newton linearization.)*
2. **Inspect learned noise SD per sample:**
   ```python
   noise_sd = {s: float(1 / np.sqrt(t)) for s, t in zip(data.samples, fit.tau_mean)}
   ```
   Typical clean CRISPR screens have `noise_sd` around `0.10–0.45` LFC. Values `> 0.8` suggest poor replicate quality or mis-normalized LFCs.
3. **Check for lethality-ceiling artifacts:**
   Plot `scores["effect"]` against `scores["sum_1way"] + scores["sum_2way"]`. A strong negative slope means lethal combinations are hitting the viability floor and generating artificial positive (`recovery`) hits. Focus on `direction == "lethality"` (`fdr_lethality`) or refit with `saturation_floor` set near the lower tail of `data.D`.
4. **Inspect outlier weights (if `student_t_df` is set):**
   Check `(fit.obs_weight < 0.2).mean()` — typically `< 5%` of constructs should be heavily downweighted.
5. **Check if `ModelC` returned 0 hits:**
   Inspect `fit.learned_pis`. If `pi_s3 ≈ 1e-4`, either the screen genuinely lacks statistical power for 3-way hits at the current noise level (as in Zhou 2020 `OVCAR8-ADR`), or `tau_slab` was too small/large; inspect `ModelB (fixed)` rankings as a secondary sensitivity check.

---

## 6. Quick Reference for AI Agents

- **Key entry points:**
  - `Gemi3.ScreenData.from_tables(lfc_df, guide_to_gene, nc_genes, sep=";", drop_same_gene=True)`
  - `Gemi3.ModelA / ModelB / ModelC(data, priors=PriorConfig(...), fit_efficacy=True, empirical_bayes=False, saturation_floor=None, student_t_df=None, pool_samples=False)`
  - `fit = model.fit(max_iter=100, tol=1e-4)` → returns `FitResult`
  - `df = Gemi3.score_interactions(data, fit)` → returns `pandas.DataFrame`
- **Common pitfalls to avoid:**
  - Never pass `fit_efficacy=True` when `data.n_samples == 1` (bilinear scale/sign ambiguity).
  - Never drop NC rows before calling `ScreenData.from_tables`; pass their gene labels in `nc_genes` instead.
  - When comparing `ModelB` vs `ModelC`, rank/threshold `ModelC` by `pip` (or `pan_pip`), not `fdr`, because `ModelC`'s point-mass posterior already incorporates sparsity calibration.
  - Always verify `fit.converged` (increase `max_iter` to `200` if `False` on large screens) and check `np.all(np.isfinite(df["effect"]))`.
