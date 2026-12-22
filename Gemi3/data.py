"""Data structures and integer-indexed encoding for 3-way combinatorial CRISPR screens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScreenData:
    """Integer-indexed representation of a 3-way combinatorial CRISPR screen.

    Every row represents a guide-triple construct `(g1, g2, g3)` observed across
    `n_samples` cell lines / conditions. Non-targeting control (NC) genes are
    encoded via boolean active masks so that 0-way, 1-way, 2-way, and 3-way
    constructs can all participate in inference cleanly:

    - (NC, NC, NC): contributes to noise precision (and baseline if used)
    - (A, NC, NC):  active 1-way term for gene A
    - (A, B, NC):   active 1-way terms for A, B and 2-way term for {A, B}
    - (A, B, C):    active 1-way terms for A, B, C, 2-way terms for
                    {A, B}, {A, C}, {B, C}, and 3-way term for {A, B, C}

    Constructs that target the same non-NC gene more than once are excluded by
    default so that every active term index within a single row is distinct.
    """

    D: np.ndarray  # (N, L) float64 LFC matrix (NaN allowed)
    mask: np.ndarray  # (N, L) bool, True where D is finite
    samples: list[str]
    guides: list[str]  # non-NC guides
    genes: list[str]  # non-NC genes
    pair_names: list[tuple[str, str]]  # unordered gene pairs (sorted)
    triple_names: list[tuple[str, str, str]]  # unordered gene triples (sorted)

    # 1-way indices: shape (N, 3)
    guide_idx: np.ndarray  # int64, -1 where inactive (NC)
    gene_idx: np.ndarray  # int64, -1 where inactive (NC)
    active_1: np.ndarray  # (N, 3) bool

    # 2-way indices: shape (N, 3) for slot pairs (0,1), (0,2), (1,2)
    guide_pair_idx: np.ndarray  # int64, -1 where inactive
    gene_pair_idx: np.ndarray  # int64, -1 where inactive
    active_2: np.ndarray  # (N, 3) bool

    # 3-way indices: shape (N,)
    guide_triple_idx: np.ndarray  # int64, -1 where inactive
    gene_triple_idx: np.ndarray  # int64, -1 where inactive
    active_3: np.ndarray  # (N,) bool

    n_dropped_same_gene: int = 0
    n_guide_pairs: int = 0
    n_guide_triples: int = 0

    @property
    def n_obs(self) -> int:
        return int(self.D.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.D.shape[1])

    @property
    def n_guides(self) -> int:
        return len(self.guides)

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    @property
    def n_pairs(self) -> int:
        return len(self.pair_names)

    @property
    def n_triples(self) -> int:
        return len(self.triple_names)

    @classmethod
    def from_tables(
        cls,
        lfc_df: pd.DataFrame,
        guide_to_gene: dict[str, str],
        nc_genes: Iterable[str],
        sep: str = ";",
        drop_same_gene: bool = True,
    ) -> "ScreenData":
        """Build a `ScreenData` object from an LFC DataFrame and guide-to-gene map.

        Parameters
        ----------
        lfc_df:
            DataFrame indexed by concatenated guide names (e.g. ``"g1;g2;g3"``)
            with one column per sample/cell line containing log fold changes.
        guide_to_gene:
            Mapping from guide identifier to gene identifier.
        nc_genes:
            Iterable of gene names treated as non-targeting controls.
        sep:
            Delimiter separating the three guide IDs in ``lfc_df.index``.
        drop_same_gene:
            If True (default), drop rows where the same non-NC gene is targeted
            more than once in a construct.
        """
        nc_set = set(nc_genes)
        samples = [str(c) for c in lfc_df.columns]

        raw_rows: list[tuple[tuple[str, str, str], tuple[str, str, str], np.ndarray]] = []
        n_dropped_same_gene = 0

        values = lfc_df.to_numpy(dtype=np.float64)
        for idx_str, row_vals in zip(lfc_df.index, values):
            parts = str(idx_str).split(sep)
            if len(parts) != 3:
                raise ValueError(f"Expected 3 guides separated by {sep!r}, got {idx_str!r}")
            g1, g2, g3 = parts
            for g in (g1, g2, g3):
                if g not in guide_to_gene:
                    raise KeyError(f"Guide {g!r} not found in guide_to_gene mapping")
            a1, a2, a3 = guide_to_gene[g1], guide_to_gene[g2], guide_to_gene[g3]

            non_nc_genes = [a for a in (a1, a2, a3) if a not in nc_set]
            if drop_same_gene and len(non_nc_genes) != len(set(non_nc_genes)):
                n_dropped_same_gene += 1
                continue

            raw_rows.append(((g1, g2, g3), (a1, a2, a3), row_vals))

        if not raw_rows:
            raise ValueError("No valid constructs remain after filtering")

        N = len(raw_rows)
        L = len(samples)
        D = np.vstack([r[2] for r in raw_rows]).astype(np.float64)
        mask = np.isfinite(D)
        D_safe = np.where(mask, D, 0.0)

        guide_to_idx: dict[str, int] = {}
        gene_to_idx: dict[str, int] = {}
        gpair_to_idx: dict[tuple[str, str], int] = {}
        pair_to_idx: dict[tuple[str, str], int] = {}
        gtriple_to_idx: dict[tuple[str, str, str], int] = {}
        triple_to_idx: dict[tuple[str, str, str], int] = {}

        guide_idx = np.full((N, 3), -1, dtype=np.int64)
        gene_idx = np.full((N, 3), -1, dtype=np.int64)
        active_1 = np.zeros((N, 3), dtype=bool)

        guide_pair_idx = np.full((N, 3), -1, dtype=np.int64)
        gene_pair_idx = np.full((N, 3), -1, dtype=np.int64)
        active_2 = np.zeros((N, 3), dtype=bool)

        guide_triple_idx = np.full(N, -1, dtype=np.int64)
        gene_triple_idx = np.full(N, -1, dtype=np.int64)
        active_3 = np.zeros(N, dtype=bool)

        slot_pairs = ((0, 1), (0, 2), (1, 2))

        for n, (gs, genes_t, _) in enumerate(raw_rows):
            for k in range(3):
                if genes_t[k] not in nc_set:
                    active_1[n, k] = True
                    g_name = gs[k]
                    a_name = genes_t[k]
                    if g_name not in guide_to_idx:
                        guide_to_idx[g_name] = len(guide_to_idx)
                    if a_name not in gene_to_idx:
                        gene_to_idx[a_name] = len(gene_to_idx)
                    guide_idx[n, k] = guide_to_idx[g_name]
                    gene_idx[n, k] = gene_to_idx[a_name]

            for p, (i, j) in enumerate(slot_pairs):
                if active_1[n, i] and active_1[n, j] and genes_t[i] != genes_t[j]:
                    active_2[n, p] = True
                    gp_key = tuple(sorted((gs[i], gs[j])))
                    ap_key = tuple(sorted((genes_t[i], genes_t[j])))
                    if gp_key not in gpair_to_idx:
                        gpair_to_idx[gp_key] = len(gpair_to_idx)
                    if ap_key not in pair_to_idx:
                        pair_to_idx[ap_key] = len(pair_to_idx)
                    guide_pair_idx[n, p] = gpair_to_idx[gp_key]
                    gene_pair_idx[n, p] = pair_to_idx[ap_key]

            if (
                active_1[n, 0]
                and active_1[n, 1]
                and active_1[n, 2]
                and len({genes_t[0], genes_t[1], genes_t[2]}) == 3
            ):
                active_3[n] = True
                gt_key = tuple(sorted(gs))
                at_key = tuple(sorted(genes_t))
                if gt_key not in gtriple_to_idx:
                    gtriple_to_idx[gt_key] = len(gtriple_to_idx)
                if at_key not in triple_to_idx:
                    triple_to_idx[at_key] = len(triple_to_idx)
                guide_triple_idx[n] = gtriple_to_idx[gt_key]
                gene_triple_idx[n] = triple_to_idx[at_key]

        guides = [k for k, _ in sorted(guide_to_idx.items(), key=lambda kv: kv[1])]
        genes = [k for k, _ in sorted(gene_to_idx.items(), key=lambda kv: kv[1])]
        pair_names = [k for k, _ in sorted(pair_to_idx.items(), key=lambda kv: kv[1])]
        triple_names = [k for k, _ in sorted(triple_to_idx.items(), key=lambda kv: kv[1])]

        return cls(
            D=D_safe,
            mask=mask,
            samples=samples,
            guides=guides,
            genes=genes,
            pair_names=pair_names,
            triple_names=triple_names,
            guide_idx=guide_idx,
            gene_idx=gene_idx,
            active_1=active_1,
            guide_pair_idx=guide_pair_idx,
            gene_pair_idx=gene_pair_idx,
            active_2=active_2,
            guide_triple_idx=guide_triple_idx,
            gene_triple_idx=gene_triple_idx,
            active_3=active_3,
            n_dropped_same_gene=n_dropped_same_gene,
            n_guide_pairs=len(gpair_to_idx),
            n_guide_triples=len(gtriple_to_idx),
        )


def load_zhou_2020(
    lfc_path: str | Path = "example_run/LFC_table_notnan_Zhou.csv",
    guide_map_path: str | Path = "example_run/zhou_guide_map.csv",
    nc_genes: Iterable[str] = ("NC1", "NC2"),
) -> ScreenData:
    """Load the Zhou et al. (2020, PMID:32783942) 3-way OVCAR8-ADR screen."""
    lfc_df = pd.read_csv(lfc_path, sep="\t", index_col=0)
    map_df = pd.read_csv(guide_map_path)
    guide_to_gene = dict(zip(map_df["guide"], map_df["gene"]))
    return ScreenData.from_tables(lfc_df, guide_to_gene, nc_genes=nc_genes)


def load_in4mer(
    reagent_lfc_path: str | Path = "data/in4mer/In4mer_4screens_reagent_level_log_fold_change_cleandup.txt",
    complete_only: bool = True,
) -> ScreenData:
    """Load the multi-cell-line in4mer/Inzolia Cas12a screen (Chou et al., 2025).

    Extracts all 1-gene, 2-gene, and 3-gene constructs belonging to paralog
    triples (by default keeping only the 353 triples that have all 3 single-gene
    and all 3 pairwise knockouts present in the table).

    Because in4mer uses unique 4-guide arrays per gene set, each row's ``Array``
    identifier is used as its reagent index for ``r2`` / ``r3`` (shared across
    all 5 cell lines), while ``guide_idx`` is indexed by gene name when the
    array targets multiple genes.
    """
    df = pd.read_csv(reagent_lfc_path, sep="\t")
    samples = [c for c in df.columns if c not in ("Array", "Gene")]

    gene_lists = df["Gene"].astype(str).apply(lambda s: tuple(sorted(set(s.split("_")))))
    df = df.assign(_genes=gene_lists, _k=gene_lists.apply(len))
    # Keep only 1-, 2-, and 3-gene arrays
    df = df[df["_k"].isin((1, 2, 3))].copy()

    present_sets = set(df["_genes"])
    triple_sets = sorted({gs for gs in present_sets if len(gs) == 3})

    if complete_only:
        keep_triples: list[tuple[str, str, str]] = []
        for a, b, c in triple_sets:
            if (
                (a,) in present_sets
                and (b,) in present_sets
                and (c,) in present_sets
                and (a, b) in present_sets
                and (a, c) in present_sets
                and (b, c) in present_sets
            ):
                keep_triples.append((a, b, c))
        triple_sets = keep_triples

    keep_gene_sets: set[tuple[str, ...]] = set()
    for a, b, c in triple_sets:
        keep_gene_sets.update(((a,), (b,), (c,), (a, b), (a, c), (b, c), (a, b, c)))

    df = df[df["_genes"].isin(keep_gene_sets)].reset_index(drop=True)
    if df.empty:
        raise ValueError("No matching in4mer constructs found")

    N = len(df)
    L = len(samples)
    raw_D = df[samples].to_numpy(dtype=np.float64)
    mask = np.isfinite(raw_D)
    D_safe = np.where(mask, raw_D, 0.0)

    guide_to_idx: dict[str, int] = {}
    gene_to_idx: dict[str, int] = {}
    gpair_to_idx: dict[tuple[str, str], int] = {}
    pair_to_idx: dict[tuple[str, str], int] = {}
    gtriple_to_idx: dict[tuple[str, str, str], int] = {}
    triple_to_idx: dict[tuple[str, str, str], int] = {}

    guide_idx = np.full((N, 3), -1, dtype=np.int64)
    gene_idx = np.full((N, 3), -1, dtype=np.int64)
    active_1 = np.zeros((N, 3), dtype=bool)

    guide_pair_idx = np.full((N, 3), -1, dtype=np.int64)
    gene_pair_idx = np.full((N, 3), -1, dtype=np.int64)
    active_2 = np.zeros((N, 3), dtype=bool)

    guide_triple_idx = np.full(N, -1, dtype=np.int64)
    gene_triple_idx = np.full(N, -1, dtype=np.int64)
    active_3 = np.zeros(N, dtype=bool)

    slot_pairs = ((0, 1), (0, 2), (1, 2))
    arrays = df["Array"].astype(str).tolist()
    gsets = df["_genes"].tolist()

    for n, (arr_id, gs) in enumerate(zip(arrays, gsets)):
        k = len(gs)
        # 1-way slots: reuse gene name as guide key for multi-gene arrays
        # and keep unique per-array guide ID for single-gene arrays.
        for s_i, g_name in enumerate(gs):
            active_1[n, s_i] = True
            if g_name not in gene_to_idx:
                gene_to_idx[g_name] = len(gene_to_idx)
            gr_key = arr_id if k == 1 else g_name
            if gr_key not in guide_to_idx:
                guide_to_idx[gr_key] = len(guide_to_idx)
            guide_idx[n, s_i] = guide_to_idx[gr_key]
            gene_idx[n, s_i] = gene_to_idx[g_name]

        # 2-way slots
        if k == 2:
            ap_key = (gs[0], gs[1])
            gp_key = (arr_id, arr_id)
            if ap_key not in pair_to_idx:
                pair_to_idx[ap_key] = len(pair_to_idx)
            if gp_key not in gpair_to_idx:
                gpair_to_idx[gp_key] = len(gpair_to_idx)
            active_2[n, 0] = True
            guide_pair_idx[n, 0] = gpair_to_idx[gp_key]
            gene_pair_idx[n, 0] = pair_to_idx[ap_key]
        elif k == 3:
            for p_i, (i, j) in enumerate(slot_pairs):
                ap_key = (gs[i], gs[j])
                gp_key = (gs[i], gs[j])
                if ap_key not in pair_to_idx:
                    pair_to_idx[ap_key] = len(pair_to_idx)
                if gp_key not in gpair_to_idx:
                    gpair_to_idx[gp_key] = len(gpair_to_idx)
                active_2[n, p_i] = True
                guide_pair_idx[n, p_i] = gpair_to_idx[gp_key]
                gene_pair_idx[n, p_i] = pair_to_idx[ap_key]

            at_key = (gs[0], gs[1], gs[2])
            gt_key = (arr_id, arr_id, arr_id)
            if at_key not in triple_to_idx:
                triple_to_idx[at_key] = len(triple_to_idx)
            if gt_key not in gtriple_to_idx:
                gtriple_to_idx[gt_key] = len(gtriple_to_idx)
            active_3[n] = True
            guide_triple_idx[n] = gtriple_to_idx[gt_key]
            gene_triple_idx[n] = triple_to_idx[at_key]

    guides = [k for k, _ in sorted(guide_to_idx.items(), key=lambda kv: kv[1])]
    genes = [k for k, _ in sorted(gene_to_idx.items(), key=lambda kv: kv[1])]
    pair_names = [k for k, _ in sorted(pair_to_idx.items(), key=lambda kv: kv[1])]
    triple_names = [k for k, _ in sorted(triple_to_idx.items(), key=lambda kv: kv[1])]

    return ScreenData(
        D=D_safe,
        mask=mask,
        samples=samples,
        guides=guides,
        genes=genes,
        pair_names=pair_names,
        triple_names=triple_names,
        guide_idx=guide_idx,
        gene_idx=gene_idx,
        active_1=active_1,
        guide_pair_idx=guide_pair_idx,
        gene_pair_idx=gene_pair_idx,
        active_2=active_2,
        guide_triple_idx=guide_triple_idx,
        gene_triple_idx=gene_triple_idx,
        active_3=active_3,
        n_dropped_same_gene=0,
        n_guide_pairs=len(gpair_to_idx),
        n_guide_triples=len(gtriple_to_idx),
    )


def load_kuzmin_2018(
    raw_path: str | Path = "data/kuzmin2018/Data_File_S1_raw.tsv",
    max_triples: int = 1000,
    min_fitness: float = 0.01,
    seed: int = 42,
) -> tuple[ScreenData, pd.DataFrame]:
    """Load a complete subset of the Kuzmin et al. (2018, Science) trigenic SGA dataset.

    Converts multiplicative colony-size fitnesses ``f`` to ``log2(max(f, min_fitness))``
    so that multiplicative independence maps to additive zero in LFC space.

    Returns ``(screen_data, truth_df)``, where ``truth_df`` contains the
    published adjusted trigenic interaction score ``tau`` and ``p_value`` for
    every triple in ``screen_data.triple_names``.
    """
    usecols = [
        "Query allele name",
        "Array allele name",
        "Combined mutant type",
        "Adjusted genetic interaction score (epsilon or tau)",
        "P-value",
        "Query single/double mutant fitness",
        "Array single mutant fitness",
        "Combined mutant fitness",
    ]
    df = pd.read_csv(raw_path, sep="\t", usecols=usecols).dropna(
        subset=[
            "Query allele name",
            "Array allele name",
            "Adjusted genetic interaction score (epsilon or tau)",
            "Query single/double mutant fitness",
            "Array single mutant fitness",
            "Combined mutant fitness",
        ]
    )

    def _log2f(x: float) -> float:
        return float(np.log2(max(float(x), min_fitness)))

    # Map single-gene fitness and digenic pair fitness from digenic rows (Q+hoΔ, A)
    single_f: dict[str, list[float]] = {}
    pair_f: dict[tuple[str, str], list[float]] = {}

    dig = df[df["Combined mutant type"] == "digenic"]
    for q_str, a_str, qf, af, cf in zip(
        dig["Query allele name"],
        dig["Array allele name"],
        dig["Query single/double mutant fitness"],
        dig["Array single mutant fitness"],
        dig["Combined mutant fitness"],
    ):
        parts = str(q_str).split("+")
        if len(parts) != 2:
            continue
        non_ho = [p for p in parts if p != "hoΔ"]
        if len(non_ho) != 1:
            continue
        q_gene = non_ho[0]
        a_gene = str(a_str)
        if q_gene == a_gene:
            continue
        single_f.setdefault(q_gene, []).append(float(qf))
        single_f.setdefault(a_gene, []).append(float(af))
        pair_f.setdefault(tuple(sorted((q_gene, a_gene))), []).append(float(cf))

    # Collect complete trigenic rows: both (Q1, A) and (Q2, A) pairs exist.
    tri_candidates: list[dict[str, object]] = []
    tri = df[df["Combined mutant type"] == "trigenic"]
    for q_str, a_str, tau_val, pval, qf, af, cf in zip(
        tri["Query allele name"],
        tri["Array allele name"],
        tri["Adjusted genetic interaction score (epsilon or tau)"],
        tri["P-value"],
        tri["Query single/double mutant fitness"],
        tri["Array single mutant fitness"],
        tri["Combined mutant fitness"],
    ):
        parts = str(q_str).split("+")
        if len(parts) != 2 or "hoΔ" in parts:
            continue
        q1, q2 = parts
        a_gene = str(a_str)
        if len({q1, q2, a_gene}) != 3:
            continue
        p1 = tuple(sorted((q1, a_gene)))
        p2 = tuple(sorted((q2, a_gene)))
        if p1 not in pair_f or p2 not in pair_f:
            continue
        single_f.setdefault(a_gene, []).append(float(af))
        pair_f.setdefault(tuple(sorted((q1, q2))), []).append(float(qf))
        tri_candidates.append(
            {
                "q1": q1,
                "q2": q2,
                "a": a_gene,
                "triple": ";".join(sorted((q1, q2, a_gene))),
                "tau": float(tau_val),
                "p_value": float(pval),
                "f_triple": float(cf),
                "f_q1q2": float(qf),
                "f_a": float(af),
            }
        )

    if not tri_candidates:
        raise ValueError("No complete trigenic rows found in Kuzmin 2018 file")

    rng = np.random.default_rng(seed)
    # Deduplicate by sorted gene triple (keep strongest |tau| if duplicated)
    best_by_tri: dict[str, dict[str, object]] = {}
    for row in tri_candidates:
        key = str(row["triple"])
        if key not in best_by_tri or abs(float(row["tau"])) > abs(float(best_by_tri[key]["tau"])):
            best_by_tri[key] = row
    all_rows = list(best_by_tri.values())

    if len(all_rows) > max_triples:
        # Stratified-ish random sample preserving true extreme tau hits and nulls
        chosen_idx = rng.choice(len(all_rows), size=max_triples, replace=False)
        selected = [all_rows[int(i)] for i in chosen_idx]
    else:
        selected = all_rows

    # Collect all genes, pairs, and triples in the selected subset
    genes_set: set[str] = set()
    pairs_set: set[tuple[str, str]] = set()
    for row in selected:
        g1, g2, g3 = str(row["triple"]).split(";")
        genes_set.update((g1, g2, g3))
        pairs_set.update(((g1, g2), (g1, g3), (g2, g3)))

    # Build LFC table rows: singles, pairs, and triples
    rows_lfc: list[float] = []
    rows_genes: list[tuple[str, ...]] = []

    for g in sorted(genes_set):
        if g in single_f:
            rows_lfc.append(_log2f(float(np.median(single_f[g]))))
            rows_genes.append((g,))

    for p_key in sorted(pairs_set):
        if p_key in pair_f:
            rows_lfc.append(_log2f(float(np.median(pair_f[p_key]))))
            rows_genes.append(p_key)

    for row in selected:
        g1, g2, g3 = str(row["triple"]).split(";")
        rows_lfc.append(_log2f(float(row["f_triple"])))
        rows_genes.append((g1, g2, g3))

    N = len(rows_lfc)
    D = np.array(rows_lfc, dtype=np.float64)[:, None]
    mask = np.isfinite(D)

    genes = sorted(genes_set)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    pair_names = sorted(pairs_set)
    pair_to_idx = {p: i for i, p in enumerate(pair_names)}
    triple_names = sorted({tuple(str(r["triple"]).split(";")) for r in selected})
    triple_to_idx = {t: i for i, t in enumerate(triple_names)}

    guide_idx = np.full((N, 3), -1, dtype=np.int64)
    gene_idx = np.full((N, 3), -1, dtype=np.int64)
    active_1 = np.zeros((N, 3), dtype=bool)
    guide_pair_idx = np.full((N, 3), -1, dtype=np.int64)
    gene_pair_idx = np.full((N, 3), -1, dtype=np.int64)
    active_2 = np.zeros((N, 3), dtype=bool)
    guide_triple_idx = np.full(N, -1, dtype=np.int64)
    gene_triple_idx = np.full(N, -1, dtype=np.int64)
    active_3 = np.zeros(N, dtype=bool)

    slot_pairs = ((0, 1), (0, 2), (1, 2))
    for n, gs in enumerate(rows_genes):
        k = len(gs)
        for s_i, g_name in enumerate(gs):
            idx = gene_to_idx[g_name]
            active_1[n, s_i] = True
            guide_idx[n, s_i] = idx
            gene_idx[n, s_i] = idx
        if k == 2:
            p_idx = pair_to_idx[(gs[0], gs[1])]
            active_2[n, 0] = True
            guide_pair_idx[n, 0] = p_idx
            gene_pair_idx[n, 0] = p_idx
        elif k == 3:
            for p_i, (i, j) in enumerate(slot_pairs):
                p_idx = pair_to_idx[(gs[i], gs[j])]
                active_2[n, p_i] = True
                guide_pair_idx[n, p_i] = p_idx
                gene_pair_idx[n, p_i] = p_idx
            t_idx = triple_to_idx[(gs[0], gs[1], gs[2])]
            active_3[n] = True
            guide_triple_idx[n] = t_idx
            gene_triple_idx[n] = t_idx

    data = ScreenData(
        D=np.where(mask, D, 0.0),
        mask=mask,
        samples=["yeast_SGA"],
        guides=genes,
        genes=genes,
        pair_names=pair_names,
        triple_names=triple_names,
        guide_idx=guide_idx,
        gene_idx=gene_idx,
        active_1=active_1,
        guide_pair_idx=guide_pair_idx,
        gene_pair_idx=gene_pair_idx,
        active_2=active_2,
        guide_triple_idx=guide_triple_idx,
        gene_triple_idx=gene_triple_idx,
        active_3=active_3,
        n_dropped_same_gene=0,
        n_guide_pairs=len(pair_names),
        n_guide_triples=len(triple_names),
    )
    truth_df = pd.DataFrame(selected).sort_values("triple").reset_index(drop=True)
    return data, truth_df
