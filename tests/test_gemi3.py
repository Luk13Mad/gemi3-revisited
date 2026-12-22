"""Tests for Gemi3 Model A, Model B, scoring, and Zhou 2020 benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Gemi3 import ModelA, ModelB, ModelC, ScreenData, load_in4mer, load_kuzmin_2018, load_zhou_2020, score_interactions, simulate_screen
from Gemi3.models import PriorConfig

HAS_IN4MER = Path("data/in4mer/In4mer_4screens_reagent_level_log_fold_change_cleandup.txt").exists()
HAS_KUZMIN = Path("data/kuzmin2018/Data_File_S1_raw.tsv").exists()


def _assert_elbo_monotonic(elbo_history: list[float], tol: float = 1e-6) -> None:
    diffs = np.diff(elbo_history)
    assert np.all(np.isfinite(elbo_history)), "ELBO contains non-finite values"
    assert np.all(diffs >= -tol), f"ELBO decreased by {-diffs.min():.3e}"


def test_elbo_monotonic_model_a_and_b() -> None:
    syn = simulate_screen(n_genes=7, n_samples=3, n_2way_hits=2, n_3way_hits=2, seed=1)
    for cls in (ModelA, ModelB):
        for fit_eff in (True, False):
            fit = cls(syn.data, fit_efficacy=fit_eff).fit(max_iter=50, tol=1e-6)
            _assert_elbo_monotonic(fit.elbo_history)
            assert np.all(fit.tau_mean > 0)
            assert np.all(fit.s3_prec > 0)
            assert np.all(np.isfinite(fit.s3_mean))
            if fit.s2_prec is not None:
                assert np.all(fit.s2_prec > 0)


def test_pure_3way_recovery_both_models() -> None:
    syn = simulate_screen(
        n_genes=8,
        n_samples=3,
        n_2way_hits=0,
        n_3way_hits=3,
        effect_3way=-1.5,
        noise_sd=0.15,
        seed=7,
    )
    for cls in (ModelA, ModelB):
        fit = cls(syn.data).fit(max_iter=80, tol=1e-5)
        _assert_elbo_monotonic(fit.elbo_history)
        scores = score_interactions(syn.data, fit)
        s0 = scores[scores["sample"] == "S0"]
        # Top-k ranking by |effect| should recover all planted 3-way hits exactly.
        k = len(syn.true_3way_triples)
        top_k = s0.reindex(s0["effect"].abs().sort_values(ascending=False).index).head(k)
        called = {tuple(r.split(";")) for r in top_k["triple"]}
        assert called == syn.true_3way_triples, f"{cls.model_name} top-{k} missed hits: {called}"
        # Parameter recovery: strong correlation between inferred and planted s3.
        est = np.array([float(s0[s0["triple"] == ";".join(t)]["effect"].iloc[0]) for t in syn.data.triple_names])
        tru = np.array([syn.true_s3[(t, "S0")] for t in syn.data.triple_names])
        corr = float(np.corrcoef(est, tru)[0, 1])
        assert corr > 0.90, f"{cls.model_name} weak s3 recovery: r={corr:.3f}"


def test_model_b_beats_model_a_under_2way_confounding() -> None:
    syn = simulate_screen(
        n_genes=8,
        n_samples=3,
        n_2way_hits=3,
        n_3way_hits=2,
        effect_2way=-1.2,
        effect_3way=-1.5,
        noise_sd=0.15,
        seed=42,
    )
    priors = PriorConfig(tau_s2=1.0, tau_s3=1.0)
    fit_a = ModelA(syn.data, priors=priors).fit(max_iter=80, tol=1e-5)
    fit_b = ModelB(syn.data, priors=priors).fit(max_iter=80, tol=1e-5)

    _assert_elbo_monotonic(fit_a.elbo_history)
    _assert_elbo_monotonic(fit_b.elbo_history)
    assert fit_b.elbo_history[-1] > fit_a.elbo_history[-1]

    scores_a = score_interactions(syn.data, fit_a)
    scores_b = score_interactions(syn.data, fit_b)

    def fp_and_tp(df: pd.DataFrame) -> tuple[int, int]:
        s0 = df[df["sample"] == "S0"]
        called = {tuple(r.split(";")) for r in s0[s0["fdr"] < 0.05]["triple"]}
        tp = len(called & syn.true_3way_triples)
        fp = len(called - syn.true_3way_triples)
        return tp, fp

    tp_a, fp_a = fp_and_tp(scores_a)
    tp_b, fp_b = fp_and_tp(scores_b)

    assert tp_b == len(syn.true_3way_triples), f"Model B missed hits: tp={tp_b}"
    assert fp_a > fp_b, f"Expected Model A ({fp_a}) to have more 2-way leakage FPs than Model B ({fp_b})"

    # Model B should rank the exact planted 3-way hits at the top by |effect|.
    s0_b = scores_b[scores_b["sample"] == "S0"]
    k = len(syn.true_3way_triples)
    top_k_b = s0_b.reindex(s0_b["effect"].abs().sort_values(ascending=False).index).head(k)
    assert {tuple(r.split(";")) for r in top_k_b["triple"]} == syn.true_3way_triples


def test_missing_values_handled_cleanly() -> None:
    syn = simulate_screen(n_genes=6, n_samples=2, n_2way_hits=1, n_3way_hits=1, seed=99)
    d_nan = syn.data.D.copy()
    rng = np.random.default_rng(123)
    drop = rng.random(d_nan.shape) < 0.1
    d_nan[drop] = np.nan

    # Rebuild ScreenData directly with masked NaNs
    mask = np.isfinite(d_nan)
    data_nan = ScreenData(
        D=np.where(mask, d_nan, 0.0),
        mask=mask,
        samples=syn.data.samples,
        guides=syn.data.guides,
        genes=syn.data.genes,
        pair_names=syn.data.pair_names,
        triple_names=syn.data.triple_names,
        guide_idx=syn.data.guide_idx,
        gene_idx=syn.data.gene_idx,
        active_1=syn.data.active_1,
        guide_pair_idx=syn.data.guide_pair_idx,
        gene_pair_idx=syn.data.gene_pair_idx,
        active_2=syn.data.active_2,
        guide_triple_idx=syn.data.guide_triple_idx,
        gene_triple_idx=syn.data.gene_triple_idx,
        active_3=syn.data.active_3,
        n_dropped_same_gene=syn.data.n_dropped_same_gene,
        n_guide_pairs=syn.data.n_guide_pairs,
        n_guide_triples=syn.data.n_guide_triples,
    )
    fit = ModelB(data_nan).fit(max_iter=40, tol=1e-5)
    _assert_elbo_monotonic(fit.elbo_history)
    assert np.all(np.isfinite(fit.s3_mean))


def test_zhou_2020_smoke() -> None:
    data = load_zhou_2020()
    assert data.n_obs > 15000
    assert data.n_samples == 1
    assert data.n_genes == 15
    assert data.n_triples == 455  # C(15, 3)

    priors = PriorConfig(tau_y=4.0, tau_s2=10.0, tau_s3=10.0)
    fit_a = ModelA(data, priors=priors, fit_efficacy=False).fit(max_iter=50, tol=1e-4)
    fit_b = ModelB(data, priors=priors, fit_efficacy=False).fit(max_iter=50, tol=1e-4)

    _assert_elbo_monotonic(fit_a.elbo_history)
    _assert_elbo_monotonic(fit_b.elbo_history)
    assert fit_b.mae_history[-1] <= fit_a.mae_history[-1], (
        "Model B should achieve equal or lower MAE than Model A on Zhou 2020"
    )
    scores_b = score_interactions(data, fit_b)
    assert len(scores_b) == 455
    assert np.all(np.isfinite(scores_b["p_value"]))


@pytest.mark.skipif(not HAS_IN4MER, reason="in4mer dataset not present locally")
def test_in4mer_multi_sample_smoke() -> None:
    data = load_in4mer(complete_only=True)
    assert data.n_samples == 5
    assert data.n_triples == 353

    priors = PriorConfig(tau_y=2.0, tau_s2=2.0, tau_s3=2.0)
    fit_a = ModelA(data, priors=priors, fit_efficacy=True).fit(max_iter=60, tol=1e-4)
    fit_b = ModelB(data, priors=priors, fit_efficacy=True).fit(max_iter=60, tol=1e-4)

    _assert_elbo_monotonic(fit_a.elbo_history)
    _assert_elbo_monotonic(fit_b.elbo_history)
    assert fit_b.mae_history[-1] < fit_a.mae_history[-1], (
        "Model B should achieve lower MAE than Model A on multi-sample in4mer data"
    )
    scores_b = score_interactions(data, fit_b)
    assert len(scores_b) == 353 * 5
    assert np.all(np.isfinite(scores_b["p_value"]))


def test_empirical_bayes_reduces_false_positives() -> None:
    syn = simulate_screen(
        n_genes=10,
        guides_per_gene=2,
        n_samples=3,
        n_2way_hits=4,
        n_3way_hits=3,
        effect_2way=-1.2,
        effect_3way=-1.5,
        noise_sd=0.15,
        seed=42,
    )
    priors = PriorConfig(tau_s2=1.0, tau_s3=1.0)
    fit_fixed = ModelB(syn.data, priors=priors, empirical_bayes=False).fit(max_iter=80, tol=1e-5)
    fit_eb = ModelB(syn.data, priors=priors, empirical_bayes=True).fit(max_iter=80, tol=1e-5)

    _assert_elbo_monotonic(fit_eb.elbo_history)
    assert fit_eb.elbo_history[-1] > fit_fixed.elbo_history[-1]

    def count_calls(fit) -> tuple[int, int]:
        s0 = score_interactions(syn.data, fit)
        s0 = s0[s0["sample"] == "S0"]
        called = {tuple(r.split(";")) for r in s0[s0["fdr"] < 0.05]["triple"]}
        return len(called & syn.true_3way_triples), len(called - syn.true_3way_triples)

    tp_f, fp_f = count_calls(fit_fixed)
    tp_e, fp_e = count_calls(fit_eb)
    assert tp_e == tp_f == len(syn.true_3way_triples)
    assert fp_e < fp_f


def test_saturation_floor_valid_and_finite() -> None:
    data = load_zhou_2020()
    priors = PriorConfig(tau_y=4.0, tau_s2=10.0, tau_s3=10.0)
    fit = ModelB(
        data,
        priors=priors,
        fit_efficacy=False,
        empirical_bayes=True,
        saturation_floor=-1.5,
    ).fit(max_iter=40, tol=1e-4)
    assert np.all(np.isfinite(fit.elbo_history))
    assert np.all(np.isfinite(fit.s3_mean))
    assert fit.mae_history[-1] < 0.1


@pytest.mark.skipif(not HAS_KUZMIN, reason="Kuzmin 2018 dataset not present locally")
def test_kuzmin_2018_trigenic_correlation() -> None:
    from scipy.stats import spearmanr

    data, truth = load_kuzmin_2018(max_triples=500, seed=42)
    priors = PriorConfig(tau_y=2.0, tau_s2=2.0, tau_s3=2.0)
    fit_a = ModelA(data, priors=priors, fit_efficacy=False, empirical_bayes=True).fit(max_iter=50, tol=1e-4)
    fit_b = ModelB(data, priors=priors, fit_efficacy=False, empirical_bayes=True).fit(max_iter=50, tol=1e-4)

    _assert_elbo_monotonic(fit_a.elbo_history)
    _assert_elbo_monotonic(fit_b.elbo_history)

    sc_a = score_interactions(data, fit_a)[["triple", "effect"]].merge(truth[["triple", "tau"]], on="triple")
    sc_b = score_interactions(data, fit_b)[["triple", "effect"]].merge(truth[["triple", "tau"]], on="triple")

    rho_a = float(spearmanr(sc_a["effect"], sc_a["tau"]).statistic)
    rho_b = float(spearmanr(sc_b["effect"], sc_b["tau"]).statistic)
    assert rho_b > rho_a, f"Expected Model B ({rho_b:.3f}) to beat Model A ({rho_a:.3f}) vs Kuzmin tau"
    assert rho_b > 0.35


def test_model_c_spike_and_slab_perfect_synthetic_separation() -> None:
    syn = simulate_screen(
        n_genes=10,
        guides_per_gene=2,
        n_samples=3,
        n_2way_hits=4,
        n_3way_hits=3,
        effect_2way=-1.2,
        effect_3way=-1.5,
        noise_sd=0.15,
        seed=42,
    )
    fit = ModelC(
        syn.data,
        priors=PriorConfig(tau_slab=1.0),
        empirical_bayes=True,
    ).fit(max_iter=100, tol=1e-5)

    _assert_elbo_monotonic(fit.elbo_history)
    assert fit.s3_pip is not None and fit.s2_pip is not None
    assert fit.learned_pis is not None

    sc = score_interactions(syn.data, fit)
    assert {"pip", "lfdr", "fdr_lethality", "fdr_recovery"}.issubset(sc.columns)
    s0 = sc[sc["sample"] == "S0"]
    called = {tuple(r.split(";")) for r in s0[s0["pip"] > 0.5]["triple"]}
    assert called == syn.true_3way_triples, f"Expected exact recovery, got {called}"


def test_model_c_pooled_student_t_elbo_and_recovery() -> None:
    syn = simulate_screen(
        n_genes=8,
        guides_per_gene=2,
        n_samples=3,
        n_2way_hits=2,
        n_3way_hits=2,
        effect_2way=-1.2,
        effect_3way=-1.4,
        noise_sd=0.15,
        seed=11,
    )
    # Inject a few extreme outlier constructs to verify Student-t robustness
    d_out = syn.data.D.copy()
    d_out[0, 0] = 6.0
    d_out[5, 1] = -6.0
    data_out = ScreenData(
        D=d_out,
        mask=syn.data.mask,
        samples=syn.data.samples,
        guides=syn.data.guides,
        genes=syn.data.genes,
        pair_names=syn.data.pair_names,
        triple_names=syn.data.triple_names,
        guide_idx=syn.data.guide_idx,
        gene_idx=syn.data.gene_idx,
        active_1=syn.data.active_1,
        guide_pair_idx=syn.data.guide_pair_idx,
        gene_pair_idx=syn.data.gene_pair_idx,
        active_2=syn.data.active_2,
        guide_triple_idx=syn.data.guide_triple_idx,
        gene_triple_idx=syn.data.gene_triple_idx,
        active_3=syn.data.active_3,
        n_dropped_same_gene=syn.data.n_dropped_same_gene,
        n_guide_pairs=syn.data.n_guide_pairs,
        n_guide_triples=syn.data.n_guide_triples,
    )

    fit = ModelC(
        data_out,
        priors=PriorConfig(tau_slab=1.0),
        empirical_bayes=True,
        pool_samples=True,
        student_t_df=5.0,
    ).fit(max_iter=80, tol=1e-5)

    _assert_elbo_monotonic(fit.elbo_history)
    assert fit.obs_weight is not None
    # Outliers should be strongly downweighted relative to typical observations
    assert fit.obs_weight[0, 0] < 0.2
    assert fit.obs_weight[5, 1] < 0.2

    sc = score_interactions(data_out, fit)
    assert {"pan_effect", "pan_pip", "pan_lfdr"}.issubset(sc.columns)
    pan = sc.drop_duplicates("triple")
    called_pan = {tuple(r.split(";")) for r in pan[pan["pan_pip"] > 0.5]["triple"]}
    assert syn.true_3way_triples.issubset(called_pan)
