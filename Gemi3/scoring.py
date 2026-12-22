"""Posterior interaction scoring and multiple-testing correction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import ScreenData
from .models import FitResult


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted p-values (FDR), preserving NaNs."""
    p = np.asarray(pvalues, dtype=np.float64)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(p)
    if not np.any(finite):
        return out

    pf = p[finite]
    m = pf.size
    order = np.argsort(pf)
    ranked = pf[order]
    adj = ranked * (m / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)

    restored = np.empty_like(pf)
    restored[order] = adj
    out[finite] = restored
    return out


def score_interactions(data: ScreenData, fit: FitResult) -> pd.DataFrame:
    """Score 3-way genetic interactions directly from variational posteriors.

    For each gene triple ``(g, h, f)`` and sample ``l``, reports:
    - ``effect``: posterior mean of the 3-way interaction ``s3``
    - ``sd``: posterior standard deviation ``1 / sqrt(precision_s3)``
    - ``z``: posterior z-score ``effect / sd``
    - ``p_value``: two-sided normal p-value against ``H0: s3 = 0``
    - ``fdr``: Benjamini-Hochberg adjusted p-value within each sample
    - ``direction``: ``"lethality"`` if ``effect < 0``, ``"recovery"`` if ``effect > 0``

    For Model B fits, also reports ``max_abs_pair`` (largest ``|s2|`` among
    the three constituent gene pairs) so users can inspect 3-way effects
    alongside pairwise interactions.
    """
    n_t = data.n_triples
    if n_t == 0:
        return pd.DataFrame()

    gene_to_idx = {g: i for i, g in enumerate(data.genes)}
    pair_to_idx = {p: i for i, p in enumerate(data.pair_names)}

    rows: list[dict[str, object]] = []
    for l_idx, sample in enumerate(data.samples):
        eff = fit.s3_mean[:, l_idx]
        sd = 1.0 / np.sqrt(fit.s3_prec[:, l_idx])
        z = eff / np.maximum(sd, 1e-12)
        pvals = 2.0 * norm.sf(np.abs(z))
        fdr = benjamini_hochberg(pvals)
        p_leth = norm.cdf(z)
        fdr_leth = benjamini_hochberg(p_leth)
        p_rec = norm.sf(z)
        fdr_rec = benjamini_hochberg(p_rec)
        pip = fit.s3_pip[:, l_idx] if fit.s3_pip is not None else None
        pan_eff = fit.s3_pan_mean
        pan_pip = fit.s3_pan_pip

        for t_idx, (g1, g2, g3) in enumerate(data.triple_names):
            i1, i2, i3 = gene_to_idx[g1], gene_to_idx[g2], gene_to_idx[g3]
            row: dict[str, object] = {
                "triple": f"{g1};{g2};{g3}",
                "gene1": g1,
                "gene2": g2,
                "gene3": g3,
                "sample": sample,
                "effect": float(eff[t_idx]),
                "sd": float(sd[t_idx]),
                "z": float(z[t_idx]),
                "p_value": float(pvals[t_idx]),
                "fdr": float(fdr[t_idx]),
                "fdr_lethality": float(fdr_leth[t_idx]),
                "fdr_recovery": float(fdr_rec[t_idx]),
                "direction": "lethality" if eff[t_idx] < 0 else "recovery",
                "sum_1way": float(
                    fit.y_mean[i1, l_idx]
                    + fit.y_mean[i2, l_idx]
                    + fit.y_mean[i3, l_idx]
                ),
            }
            if pip is not None:
                p_inc = float(pip[t_idx])
                row["pip"] = p_inc
                row["lfdr"] = 1.0 - p_inc
            if pan_eff is not None:
                row["pan_effect"] = float(pan_eff[t_idx])
            if pan_pip is not None:
                pp = float(pan_pip[t_idx])
                row["pan_pip"] = pp
                row["pan_lfdr"] = 1.0 - pp
            if fit.s2_mean is not None:
                p_vals_2 = []
                for pair in ((g1, g2), (g1, g3), (g2, g3)):
                    key = tuple(sorted(pair))
                    if key in pair_to_idx:
                        p_vals_2.append(float(fit.s2_mean[pair_to_idx[key], l_idx]))
                row["sum_2way"] = float(sum(p_vals_2)) if p_vals_2 else 0.0
                row["max_abs_2way"] = float(max(abs(v) for v in p_vals_2)) if p_vals_2 else 0.0
            rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(["sample", "p_value"], ascending=[True, True]).reset_index(drop=True)
    return df
