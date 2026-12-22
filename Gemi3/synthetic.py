"""Synthetic planted-truth 3-way combinatorial CRISPR screen generator."""

from __future__ import annotations

import itertools as itt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import ScreenData


@dataclass
class SyntheticScreen:
    """Synthetic screen together with its ground-truth latent parameters."""

    data: ScreenData
    true_y: dict[tuple[str, str], float]
    true_s2: dict[tuple[tuple[str, str], str], float]
    true_s3: dict[tuple[tuple[str, str, str], str], float]
    true_2way_pairs: set[tuple[str, str]]
    true_3way_triples: set[tuple[str, str, str]]
    noise_sd: float


def simulate_screen(
    n_genes: int = 8,
    guides_per_gene: int = 2,
    n_samples: int = 3,
    n_2way_hits: int = 3,
    n_3way_hits: int = 3,
    effect_2way: float = -1.2,
    effect_3way: float = -1.5,
    noise_sd: float = 0.15,
    guide_efficacy_sd: float = 0.15,
    include_nc_controls: bool = True,
    seed: int = 42,
) -> SyntheticScreen:
    """Generate a synthetic 3-way combinatorial CRISPR screen with planted truth.

    Includes NC controls (`(NC, NC, NC)`, `(A, NC, NC)`, `(A, B, NC)`) and all
    distinct 3-gene combinations `(A, B, C)` with `guides_per_gene` guides per
    gene. Both strong 2-way interactions and true 3-way interactions are planted
    so that Model A vs Model B can be compared directly.
    """
    rng = np.random.default_rng(seed)

    genes = [f"G{i}" for i in range(n_genes)]
    samples = [f"S{l}" for l in range(n_samples)]

    guide_to_gene: dict[str, str] = {}
    gene_to_guides: dict[str, list[str]] = {}
    for g in genes:
        gs = [f"{g}g{j}" for j in range(guides_per_gene)]
        gene_to_guides[g] = gs
        for gr in gs:
            guide_to_gene[gr] = g

    nc_genes = ("NC1", "NC2")
    nc_guides = ["NC1g0", "NC2g0"]
    if include_nc_controls:
        guide_to_gene["NC1g0"] = "NC1"
        guide_to_gene["NC2g0"] = "NC2"

    # Sample-independent guide efficacies centered at 1.0
    x_eff = {
        gr: float(np.clip(rng.normal(1.0, guide_efficacy_sd), 0.5, 1.5))
        for gr in guide_to_gene
        if guide_to_gene[gr] not in nc_genes
    }

    # True 1-way gene effects
    true_y: dict[tuple[str, str], float] = {}
    for g in genes:
        base = rng.normal(0.0, 0.4)
        for s in samples:
            true_y[(g, s)] = float(base + rng.normal(0.0, 0.15))

    # True 2-way hits
    all_pairs = list(itt.combinations(genes, 2))
    hit_pair_idx = rng.choice(len(all_pairs), size=min(n_2way_hits, len(all_pairs)), replace=False)
    true_2way_pairs = {tuple(sorted(all_pairs[i])) for i in hit_pair_idx}
    true_s2: dict[tuple[tuple[str, str], str], float] = {}
    for pair in all_pairs:
        key = tuple(sorted(pair))
        is_hit = key in true_2way_pairs
        for s in samples:
            true_s2[(key, s)] = float(effect_2way + rng.normal(0.0, 0.1)) if is_hit else 0.0

    # True 3-way hits (chosen to avoid overlapping exact 2-way pairs? allowed either way)
    all_triples = list(itt.combinations(genes, 3))
    hit_tri_idx = rng.choice(len(all_triples), size=min(n_3way_hits, len(all_triples)), replace=False)
    true_3way_triples = {tuple(sorted(all_triples[i])) for i in hit_tri_idx}
    true_s3: dict[tuple[tuple[str, str, str], str], float] = {}
    for tri in all_triples:
        key = tuple(sorted(tri))
        is_hit = key in true_3way_triples
        for s in samples:
            true_s3[(key, s)] = float(effect_3way + rng.normal(0.0, 0.1)) if is_hit else 0.0

    # Build construct list
    construct_index: list[str] = []
    lfc_rows: list[np.ndarray] = []

    def add_construct(g1: str, g2: str, g3: str) -> None:
        a1, a2, a3 = guide_to_gene[g1], guide_to_gene[g2], guide_to_gene[g3]
        vals = np.zeros(n_samples, dtype=np.float64)
        for l_idx, s in enumerate(samples):
            mu = 0.0
            for gr, a in ((g1, a1), (g2, a2), (g3, a3)):
                if a not in nc_genes:
                    mu += x_eff[gr] * true_y[(a, s)]
            for (ga, gb), (aa, ab) in (
                ((g1, g2), (a1, a2)),
                ((g1, g3), (a1, a3)),
                ((g2, g3), (a2, a3)),
            ):
                if aa not in nc_genes and ab not in nc_genes and aa != ab:
                    r2 = 0.5 * (x_eff[ga] + x_eff[gb])
                    mu += r2 * true_s2[(tuple(sorted((aa, ab))), s)]
            if a1 not in nc_genes and a2 not in nc_genes and a3 not in nc_genes:
                r3 = (x_eff[g1] + x_eff[g2] + x_eff[g3]) / 3.0
                mu += r3 * true_s3[(tuple(sorted((a1, a2, a3))), s)]
            vals[l_idx] = mu + rng.normal(0.0, noise_sd)
        construct_index.append(f"{g1};{g2};{g3}")
        lfc_rows.append(vals)

    if include_nc_controls:
        # 0-way
        add_construct(nc_guides[0], nc_guides[0], nc_guides[0])
        add_construct(nc_guides[0], nc_guides[1], nc_guides[0])
        # 1-way
        for g in genes:
            for gr in gene_to_guides[g]:
                add_construct(gr, nc_guides[0], nc_guides[1])
        # 2-way
        for a, b in all_pairs:
            for ga in gene_to_guides[a]:
                for gb in gene_to_guides[b]:
                    add_construct(ga, gb, nc_guides[0])

    # 3-way
    for a, b, c in all_triples:
        for ga in gene_to_guides[a]:
            for gb in gene_to_guides[b]:
                for gc in gene_to_guides[c]:
                    add_construct(ga, gb, gc)

    lfc_df = pd.DataFrame(np.vstack(lfc_rows), index=construct_index, columns=samples)
    data = ScreenData.from_tables(lfc_df, guide_to_gene, nc_genes=nc_genes)

    return SyntheticScreen(
        data=data,
        true_y=true_y,
        true_s2=true_s2,
        true_s3=true_s3,
        true_2way_pairs=true_2way_pairs,
        true_3way_triples=true_3way_triples,
        noise_sd=noise_sd,
    )
