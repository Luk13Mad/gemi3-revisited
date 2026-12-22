"""Benchmark ModelA, ModelB, and ModelC across synthetic and published 3-way datasets."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from Gemi3 import (
    ModelA,
    ModelB,
    ModelC,
    load_in4mer,
    load_kuzmin_2018,
    load_zhou_2020,
    score_interactions,
    simulate_screen,
)
from Gemi3.models import PriorConfig


def evaluate_calls(
    scores: pd.DataFrame,
    true_triples: set[tuple[str, str, str]],
    use_pip: bool = False,
) -> dict[str, float]:
    s0 = scores[scores["sample"] == "S0"]
    if use_pip and "pip" in s0.columns:
        called = {tuple(r.split(";")) for r in s0[s0["pip"] > 0.5]["triple"]}
    else:
        called = {tuple(r.split(";")) for r in s0[s0["fdr"] < 0.05]["triple"]}
    tp = len(called & true_triples)
    fp = len(called - true_triples)
    fn = len(true_triples - called)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
    }


def main() -> None:
    print("=" * 76)
    print("1. Synthetic benchmark: 3-way hits + strong 2-way confounding")
    print("=" * 76)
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
    print(
        f"Constructs: {syn.data.n_obs}, samples: {syn.data.n_samples}, "
        f"genes: {syn.data.n_genes}, pairs: {syn.data.n_pairs}, triples: {syn.data.n_triples}"
    )

    syn_priors = PriorConfig(tau_s2=1.0, tau_s3=1.0, tau_slab=1.0)
    for label, model, use_pip in [
        ("ModelA (fixed)", ModelA(syn.data, priors=syn_priors), False),
        ("ModelB (fixed)", ModelB(syn.data, priors=syn_priors), False),
        ("ModelB (EB)", ModelB(syn.data, priors=syn_priors, empirical_bayes=True), False),
        ("ModelC (collapsed)", ModelC(syn.data, priors=syn_priors, empirical_bayes=True), True),
        (
            "ModelC (pool+t5)",
            ModelC(syn.data, priors=syn_priors, empirical_bayes=True, pool_samples=True, student_t_df=5.0),
            True,
        ),
    ]:
        t0 = time.perf_counter()
        fit = model.fit(max_iter=100, tol=1e-5)
        dt = time.perf_counter() - t0
        sc = score_interactions(syn.data, fit)
        m = evaluate_calls(sc, syn.true_3way_triples, use_pip=use_pip)
        print(
            f"{label:20s} it={fit.n_iter:3d} ({dt:4.2f}s) | "
            f"ELBO={fit.elbo_history[-1]:8.1f} | MAE={fit.mae_history[-1]:.4f} | "
            f"TP={m['tp']} FP={m['fp']:2d} Prec={m['precision']:.2f} Rec={m['recall']:.2f}"
        )

    print("\n" + "=" * 76)
    print("2. Zhou et al. (2020, PMID:32783942) — OVCAR8-ADR (single cell line)")
    print("=" * 76)
    zhou = load_zhou_2020()
    known = {("CDK4", "MAP2K1", "POLA1"), ("DNMT1", "EGFR", "POLA1"), ("DNMT1", "ERBB2", "POLA1")}
    z_priors = PriorConfig(tau_y=4.0, tau_s2=10.0, tau_s3=10.0, tau_slab=10.0)
    for label, model in [
        ("ModelA (fixed)", ModelA(zhou, priors=z_priors, fit_efficacy=False)),
        ("ModelB (fixed)", ModelB(zhou, priors=z_priors, fit_efficacy=False)),
        ("ModelC (collapsed)", ModelC(zhou, priors=z_priors, fit_efficacy=False, empirical_bayes=True)),
    ]:
        t0 = time.perf_counter()
        fit = model.fit(max_iter=100, tol=1e-4)
        dt = time.perf_counter() - t0
        sc = score_interactions(zhou, fit)
        if "pip" in sc.columns:
            hits_str = f"PIP>0.5={int((sc['pip'] > 0.5).sum())}"
        else:
            hits_str = f"FDR<0.05={int((sc['fdr'] < 0.05).sum())}"
        print(
            f"{label:20s} it={fit.n_iter:3d} ({dt:4.2f}s) | "
            f"ELBO={fit.elbo_history[-1]:8.1f} | MAE={fit.mae_history[-1]:.4f} | {hits_str}"
        )
        for tri in sorted(known):
            row = sc[sc["triple"] == ";".join(tri)].iloc[0]
            extra = f"pip={row['pip']:.4f}" if "pip" in row else f"fdr={row['fdr']:.2e}"
            print(f"    {row['triple']:22s} eff={row['effect']:+.3f} z={row['z']:+6.2f} {extra}")

    if Path("data/in4mer/In4mer_4screens_reagent_level_log_fold_change_cleandup.txt").exists():
        print("\n" + "=" * 76)
        print("3. in4mer / Inzolia Cas12a (5 human cancer cell lines, 353 complete triples)")
        print("=" * 76)
        in4 = load_in4mer(complete_only=True)
        in4_priors = PriorConfig(tau_y=2.0, tau_s2=2.0, tau_s3=2.0, tau_slab=1.0, pi_s2=0.05, pi_s3=0.02)
        fit_c = ModelC(
            in4, priors=in4_priors, fit_efficacy=True, empirical_bayes=True, pool_samples=True, student_t_df=5.0
        ).fit(max_iter=80, tol=1e-4)
        sc_c = score_interactions(in4, fit_c)
        pan = sc_c.drop_duplicates("triple")
        pan_leth = pan[pan["pan_effect"] < 0].sort_values("pan_pip", ascending=False).head(6)
        print(f"ModelC (pool+t5): ELBO={fit_c.elbo_history[-1]:.1f} | MAE={fit_c.mae_history[-1]:.4f}")
        print("  Top pan-cell-line lethality hits:")
        for _, r in pan_leth.iterrows():
            print(f"    {r['triple']:26s} pan_eff={r['pan_effect']:+.3f} pan_pip={r['pan_pip']:.4f}")

    if Path("data/kuzmin2018/Data_File_S1_raw.tsv").exists():
        print("\n" + "=" * 76)
        print("4. Kuzmin et al. (2018, Science) — 2,000 yeast trigenic mutants")
        print("=" * 76)
        kuz, truth = load_kuzmin_2018(max_triples=2000, seed=42)
        k_priors = PriorConfig(tau_y=2.0, tau_s2=2.0, tau_s3=2.0, tau_slab=2.0, pi_s2=0.15, pi_s3=0.05)
        for label, model in [
            ("ModelB (fixed)", ModelB(kuz, priors=k_priors, fit_efficacy=False)),
            ("ModelC (collapsed)", ModelC(kuz, priors=k_priors, fit_efficacy=False, empirical_bayes=True)),
        ]:
            fit_k = model.fit(max_iter=80, tol=1e-4)
            sc_k = score_interactions(kuz, fit_k)[["triple", "effect"]].merge(
                truth[["triple", "tau", "p_value"]], on="triple"
            )
            strong = sc_k[(sc_k["p_value"] < 0.05) & (sc_k["tau"].abs() > 0.08)]
            r_p = float(pearsonr(sc_k["effect"], sc_k["tau"]).statistic)
            r_s = float(spearmanr(sc_k["effect"], sc_k["tau"]).statistic)
            sign_acc = float(np.mean(np.sign(strong["effect"]) == np.sign(strong["tau"])))
            print(
                f"{label:20s} ELBO={fit_k.elbo_history[-1]:8.1f} | MAE={fit_k.mae_history[-1]:.4f} | "
                f"r={r_p:+.3f} rho={r_s:+.3f} sign_acc={sign_acc:.3f}"
            )


if __name__ == "__main__":
    main()
