"""Benchmark Model A vs Model B on synthetic data and Zhou et al. (2020)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from Gemi3 import ModelA, ModelB, load_zhou_2020, score_interactions, simulate_screen
from Gemi3.models import PriorConfig


def evaluate_calls(
    scores: pd.DataFrame, true_triples: set[tuple[str, str, str]], fdr_thresh: float = 0.05
) -> dict[str, float]:
    s0 = scores[scores["sample"] == "S0"]
    called = {tuple(r.split(";")) for r in s0[s0["fdr"] < fdr_thresh]["triple"]}
    tp = len(called & true_triples)
    fp = len(called - true_triples)
    fn = len(true_triples - called)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec}


def main() -> None:
    print("=" * 72)
    print("1. Synthetic benchmark: 3-way hits + strong 2-way confounding")
    print("=" * 72)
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
    print(f"Planted 2-way hits: {sorted(syn.true_2way_pairs)}")
    print(f"Planted 3-way hits: {sorted(syn.true_3way_triples)}\n")

    priors = PriorConfig(tau_s2=1.0, tau_s3=1.0)
    for cls in (ModelA, ModelB):
        t0 = time.perf_counter()
        fit = cls(syn.data, priors=priors).fit(max_iter=100, tol=1e-5)
        dt = time.perf_counter() - t0
        scores = score_interactions(syn.data, fit)
        m = evaluate_calls(scores, syn.true_3way_triples)
        print(
            f"{cls.model_name}: {fit.n_iter:2d} iters in {dt:.3f}s | "
            f"ELBO={fit.elbo_history[-1]:9.2f} | MAE={fit.mae_history[-1]:.4f} | "
            f"TP={m['tp']} FP={m['fp']} FN={m['fn']} "
            f"Prec={m['precision']:.2f} Rec={m['recall']:.2f}"
        )

    print("\n" + "=" * 72)
    print("2. Zhou et al. (2020, PMID:32783942) — OVCAR8-ADR (single cell line)")
    print("=" * 72)
    zhou = load_zhou_2020()
    print(
        f"Constructs kept: {zhou.n_obs} (dropped {zhou.n_dropped_same_gene} same-gene), "
        f"genes: {zhou.n_genes}, pairs: {zhou.n_pairs}, triples: {zhou.n_triples}"
    )
    known = {
        ("CDK4", "MAP2K1", "POLA1"),
        ("DNMT1", "EGFR", "POLA1"),
        ("DNMT1", "ERBB2", "POLA1"),
    }

    z_priors = PriorConfig(tau_y=4.0, tau_s2=10.0, tau_s3=10.0)
    for cls in (ModelA, ModelB):
        t0 = time.perf_counter()
        fit = cls(zhou, priors=z_priors, fit_efficacy=False).fit(max_iter=100, tol=1e-4)
        dt = time.perf_counter() - t0
        scores = score_interactions(zhou, fit)
        n_sig = int((scores["fdr"] < 0.05).sum())
        print(
            f"\n{cls.model_name}: {fit.n_iter:2d} iters in {dt:.3f}s | "
            f"ELBO={fit.elbo_history[-1]:9.2f} | MAE={fit.mae_history[-1]:.4f} | "
            f"noise_sd={1.0 / np.sqrt(fit.tau_mean[0]):.4f} | FDR<0.05 hits={n_sig}"
        )
        print("  Known Zhou et al. triples:")
        for tri in sorted(known):
            row = scores[scores["triple"] == ";".join(tri)].iloc[0]
            extra = f" | sum_2way={row['sum_2way']:+.3f}" if "sum_2way" in row else ""
            print(
                f"    {row['triple']:22s} eff={row['effect']:+.3f} "
                f"z={row['z']:+6.2f} p={row['p_value']:.2e} fdr={row['fdr']:.2e}{extra}"
            )
        print("  Top 5 triples by |z|:")
        top5 = scores.reindex(scores["z"].abs().sort_values(ascending=False).index).head(5)
        for _, row in top5.iterrows():
            mark = " *" if tuple(row["triple"].split(";")) in known else ""
            print(
                f"    {row['triple']:22s} eff={row['effect']:+.3f} "
                f"z={row['z']:+6.2f} fdr={row['fdr']:.2e}{mark}"
            )


if __name__ == "__main__":
    main()
