"""Mean-field Variational Bayes (CAVI) models for 3-way combinatorial CRISPR screens.

Three models share the same exact integer-indexed sequential CAVI engine:

- **ModelA** (Fixed GEMINI-style 3-way model):
      D_{n,l} ~ N(sum_k a1_{n,k} x_{g_k} y_{a_k,l}
                  + a3_n r3_{t3} s3_{c3,l},  (tau_l * lam_{n,l})^{-1})

- **ModelB** (Hierarchical 1-way + 2-way + 3-way model, Gaussian priors):
      D_{n,l} ~ N(sum_k a1_{n,k} x_{g_k} y_{a_k,l}
                  + sum_p a2_{n,p} r2_{t2_p} s2_{c2_p,l}
                  + a3_n r3_{t3} s3_{c3,l},  (tau_l * lam_{n,l})^{-1})

- **ModelC** (Hierarchical 1+2+3-way with exact collapsed spike-and-slab priors):
      Uses the coupled variational family q(s_j, z_j) = q(z_j) q(s_j | z_j)
      (Carbonetto & Stephens 2012) with exact closed-form slab Bayes Factors,
      optional Empirical Bayes updates for both sparsity pi and slab precision
      tau_slab, optional Student-t heavy-tailed observation noise (lam_{n,l}),
      and optional cross-cell-line hierarchical pooling:
          s_{c,l} = s_bar_c + delta_{c,l}
      to borrow statistical strength across cell lines while preserving
      context-specific interactions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln

from .data import ScreenData


@dataclass(frozen=True)
class PriorConfig:
    """Conjugate Gaussian/Gamma and spike-and-slab prior hyperparameters."""

    mu_x: float = 1.0
    tau_x: float = 10.0
    mu_y: float = 0.0
    tau_y: float = 4.0

    mu_r2: float = 1.0
    tau_r2: float = 10.0
    mu_s2: float = 0.0
    tau_s2: float = 10.0

    mu_r3: float = 1.0
    tau_r3: float = 10.0
    mu_s3: float = 0.0
    tau_s3: float = 10.0

    # Collapsed point-mass spike-and-slab hyperparameters (ModelC)
    tau_slab: float = 2.0
    pi_s2: float = 0.10
    pi_s3: float = 0.05
    pi_pan_s2: float = 0.10
    pi_pan_s3: float = 0.05

    alpha_tau: float = 1.0
    beta_tau: float = 0.05


@dataclass
class FitResult:
    """Variational posterior summary returned by `ModelA` / `ModelB` / `ModelC`."""

    model_name: str
    x_mean: np.ndarray
    x_prec: np.ndarray
    y_mean: np.ndarray
    y_prec: np.ndarray
    r3_mean: np.ndarray
    r3_prec: np.ndarray
    s3_mean: np.ndarray  # Total effective 3-way mean (pan + delta if pooled)
    s3_prec: np.ndarray  # Effective precision (delta precision if pooled)
    tau_alpha: np.ndarray
    tau_beta: np.ndarray
    elbo_history: list[float]
    mae_history: list[float]
    converged: bool
    n_iter: int
    r2_mean: np.ndarray | None = None
    r2_prec: np.ndarray | None = None
    s2_mean: np.ndarray | None = None
    s2_prec: np.ndarray | None = None
    s2_pip: np.ndarray | None = None
    s3_pip: np.ndarray | None = None
    # Cross-cell-line pooled pan-sample posteriors (populated when pool_samples=True & L>=2)
    s2_pan_mean: np.ndarray | None = None
    s2_pan_prec: np.ndarray | None = None
    s2_pan_pip: np.ndarray | None = None
    s3_pan_mean: np.ndarray | None = None
    s3_pan_prec: np.ndarray | None = None
    s3_pan_pip: np.ndarray | None = None
    # Student-t per-observation scale expectation (populated when student_t_df is set)
    obs_weight: np.ndarray | None = None
    learned_taus: dict[str, float] | None = None
    learned_pis: dict[str, float] | None = None

    @property
    def tau_mean(self) -> np.ndarray:
        return self.tau_alpha / self.tau_beta


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _gaussian_kl(
    mean: np.ndarray,
    prec: np.ndarray,
    prior_mu: float,
    prior_tau: float,
) -> float:
    """Exact KL(N(mean, 1/prec) || N(prior_mu, 1/prior_tau)) summed over all entries."""
    return float(
        0.5
        * np.sum(
            prior_tau * ((mean - prior_mu) ** 2 + 1.0 / prec)
            - 1.0
            + np.log(prec / prior_tau)
        )
    )


def _gamma_kl(
    alpha: np.ndarray | float,
    beta: np.ndarray,
    alpha0: float,
    beta0: float,
    mask: np.ndarray | None = None,
) -> float:
    """Exact KL(Gamma(alpha, beta) || Gamma(alpha0, beta0)) summed over active entries."""
    kl = (
        (alpha - alpha0) * digamma(alpha)
        - gammaln(alpha)
        + gammaln(alpha0)
        + alpha0 * np.log(beta / beta0)
        + alpha * (beta0 - beta) / beta
    )
    if mask is not None:
        return float(np.sum(kl * mask))
    return float(np.sum(kl))


def _collapsed_ss_kl(
    slab_m: np.ndarray,
    slab_p: np.ndarray,
    pip: np.ndarray,
    pi: float,
    tau_slab: float,
) -> float:
    """Exact KL(q(s, z) || p(s, z)) for coupled point-mass spike-and-slab."""
    eps = 1e-12
    phi = np.clip(pip, eps, 1.0 - eps)
    pi_c = float(np.clip(pi, eps, 1.0 - eps))
    kl_z = phi * np.log(phi / pi_c) + (1.0 - phi) * np.log((1.0 - phi) / (1.0 - pi_c))
    kl_s = 0.5 * pip * (
        tau_slab * (slab_m * slab_m + 1.0 / slab_p)
        - 1.0
        + np.log(slab_p / tau_slab)
    )
    return float(np.sum(kl_z + kl_s))


class _BaseCAVIModel:
    """Shared exact sequential (Gauss-Seidel) mean-field CAVI engine."""

    model_name: str = "base"
    include_2way: bool = False
    use_spike_slab: bool = False

    def __init__(
        self,
        data: ScreenData,
        priors: PriorConfig | None = None,
        fit_efficacy: bool = True,
        empirical_bayes: bool = False,
        eb_min_prec: float = 0.05,
        eb_max_prec: float = 1e4,
        saturation_floor: float | None = None,
        student_t_df: float | None = None,
        pool_samples: bool = False,
    ) -> None:
        self.data = data
        self.priors = priors or PriorConfig()
        self.fit_efficacy = fit_efficacy
        self.empirical_bayes = empirical_bayes
        self.eb_min_prec = eb_min_prec
        self.eb_max_prec = eb_max_prec
        self.saturation_floor = saturation_floor
        if saturation_floor is not None and saturation_floor >= 0:
            raise ValueError(f"saturation_floor must be < 0, got {saturation_floor}")
        self._v0 = float(2.0**saturation_floor) if saturation_floor is not None else 0.0

        if student_t_df is not None and student_t_df <= 0:
            raise ValueError(f"student_t_df must be > 0, got {student_t_df}")
        self.student_t_df = float(student_t_df) if student_t_df is not None else None
        # Cross-sample pooling only applies when there are at least 2 samples.
        self.pool_samples = bool(pool_samples and data.n_samples >= 2)

        self._mask_f = data.mask.astype(np.float64)
        self._n_obs_per_sample = self._mask_f.sum(axis=0)

        self._slots_1: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for k in range(3):
            rows = np.flatnonzero(data.active_1[:, k])
            self._slots_1.append((rows, data.guide_idx[rows, k], data.gene_idx[rows, k]))

        self._slots_2: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for p in range(3):
            rows = np.flatnonzero(data.active_2[:, p])
            self._slots_2.append(
                (rows, data.guide_pair_idx[rows, p], data.gene_pair_idx[rows, p])
            )

        rows3 = np.flatnonzero(data.active_3)
        self._slot_3 = (rows3, data.guide_triple_idx[rows3], data.gene_triple_idx[rows3])

        self._adj_x = self._build_adj(data.n_guides, self._slots_1, use_first=True)
        self._adj_y = self._build_adj(data.n_genes, self._slots_1, use_first=False)
        if self.include_2way:
            self._adj_r2 = self._build_adj(data.n_guide_pairs, self._slots_2, use_first=True)
            self._adj_s2 = self._build_adj(data.n_pairs, self._slots_2, use_first=False)
        self._adj_r3 = self._build_adj(data.n_guide_triples, [self._slot_3], use_first=True)
        self._adj_s3 = self._build_adj(data.n_triples, [self._slot_3], use_first=False)

    @staticmethod
    def _build_adj(
        n_items: int,
        slots: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        use_first: bool,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        rows_acc: list[list[np.ndarray]] = [[] for _ in range(n_items)]
        part_acc: list[list[np.ndarray]] = [[] for _ in range(n_items)]
        for rows, ui, vi in slots:
            if rows.size == 0:
                continue
            target = ui if use_first else vi
            partner = vi if use_first else ui
            order = np.argsort(target, kind="stable")
            t_sorted = target[order]
            r_sorted = rows[order]
            p_sorted = partner[order]
            uniq, starts, counts = np.unique(t_sorted, return_index=True, return_counts=True)
            for idx, st, ct in zip(uniq, starts, counts):
                rows_acc[int(idx)].append(r_sorted[st : st + ct])
                part_acc[int(idx)].append(p_sorted[st : st + ct])

        adj: list[tuple[np.ndarray, np.ndarray]] = []
        empty = np.empty(0, dtype=np.int64)
        for i in range(n_items):
            if rows_acc[i]:
                adj.append((np.concatenate(rows_acc[i]), np.concatenate(part_acc[i])))
            else:
                adj.append((empty, empty))
        return adj

    def _init_params(self) -> dict[str, np.ndarray]:
        d = self.data
        p = self.priors
        N, L = d.D.shape

        s3_init_p = p.tau_slab if self.use_spike_slab else p.tau_s3
        s2_init_p = p.tau_slab if self.use_spike_slab else p.tau_s2

        params: dict[str, np.ndarray] = {
            "x_m": np.full(d.n_guides, p.mu_x, dtype=np.float64),
            "x_p": np.full(d.n_guides, p.tau_x, dtype=np.float64),
            "y_m": np.full((d.n_genes, L), p.mu_y, dtype=np.float64),
            "y_p": np.full((d.n_genes, L), p.tau_y, dtype=np.float64),
            "r3_m": np.full(d.n_guide_triples, p.mu_r3, dtype=np.float64),
            "r3_p": np.full(d.n_guide_triples, p.tau_r3, dtype=np.float64),
            "s3_m": np.zeros((d.n_triples, L), dtype=np.float64),
            "s3_p": np.full((d.n_triples, L), s3_init_p, dtype=np.float64),
            "s3_sm": np.zeros((d.n_triples, L), dtype=np.float64),
            "s3_sp": np.full((d.n_triples, L), s3_init_p, dtype=np.float64),
            "s3_pip": np.full((d.n_triples, L), p.pi_s3 if self.use_spike_slab else 1.0, dtype=np.float64),
            "tau_a": np.full(L, p.alpha_tau, dtype=np.float64),
            "tau_b": np.full(L, p.beta_tau, dtype=np.float64),
        }

        if self.pool_samples:
            params["s3_pan_m"] = np.zeros(d.n_triples, dtype=np.float64)
            params["s3_pan_p"] = np.full(d.n_triples, s3_init_p, dtype=np.float64)
            params["s3_pan_sm"] = np.zeros(d.n_triples, dtype=np.float64)
            params["s3_pan_sp"] = np.full(d.n_triples, s3_init_p, dtype=np.float64)
            params["s3_pan_pip"] = np.full(
                d.n_triples, p.pi_pan_s3 if self.use_spike_slab else 1.0, dtype=np.float64
            )

        if not self.fit_efficacy:
            params["x_m"][:] = 1.0
            params["x_p"][:] = np.inf
            params["r3_m"][:] = 1.0
            params["r3_p"][:] = np.inf

        if self.include_2way:
            params["r2_m"] = np.full(d.n_guide_pairs, p.mu_r2, dtype=np.float64)
            params["r2_p"] = np.full(d.n_guide_pairs, p.tau_r2, dtype=np.float64)
            params["s2_m"] = np.zeros((d.n_pairs, L), dtype=np.float64)
            params["s2_p"] = np.full((d.n_pairs, L), s2_init_p, dtype=np.float64)
            params["s2_sm"] = np.zeros((d.n_pairs, L), dtype=np.float64)
            params["s2_sp"] = np.full((d.n_pairs, L), s2_init_p, dtype=np.float64)
            params["s2_pip"] = np.full(
                (d.n_pairs, L), p.pi_s2 if self.use_spike_slab else 1.0, dtype=np.float64
            )
            if not self.fit_efficacy:
                params["r2_m"][:] = 1.0
                params["r2_p"][:] = np.inf
            if self.pool_samples:
                params["s2_pan_m"] = np.zeros(d.n_pairs, dtype=np.float64)
                params["s2_pan_p"] = np.full(d.n_pairs, s2_init_p, dtype=np.float64)
                params["s2_pan_sm"] = np.zeros(d.n_pairs, dtype=np.float64)
                params["s2_pan_sp"] = np.full(d.n_pairs, s2_init_p, dtype=np.float64)
                params["s2_pan_pip"] = np.full(
                    d.n_pairs, p.pi_pan_s2 if self.use_spike_slab else 1.0, dtype=np.float64
                )

        if self.student_t_df is not None:
            half_nu = 0.5 * self.student_t_df
            params["lam_a"] = np.full((N, L), half_nu + 0.5, dtype=np.float64)
            params["lam_b"] = np.full((N, L), half_nu + 0.5, dtype=np.float64)
            params["lam_m"] = np.ones((N, L), dtype=np.float64)

        for l_idx in range(L):
            vals = d.D[d.mask[:, l_idx], l_idx]
            var = float(np.var(vals)) if vals.size > 1 else 0.1
            var = max(var, 1e-4)
            n_l = float(self._n_obs_per_sample[l_idx])
            params["tau_a"][l_idx] = p.alpha_tau + 0.5 * n_l
            params["tau_b"][l_idx] = p.beta_tau + 0.5 * n_l * var

        return params

    @staticmethod
    def _second_moment(mean: np.ndarray, prec: np.ndarray) -> np.ndarray:
        return mean * mean + np.where(np.isfinite(prec), 1.0 / prec, 0.0)

    @staticmethod
    def _ss_second_moment(slab_m: np.ndarray, slab_p: np.ndarray, pip: np.ndarray) -> np.ndarray:
        return pip * (slab_m * slab_m + 1.0 / slab_p)

    def _s_moments(self, params: dict[str, np.ndarray], prefix: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, second_moment) of total s = s_pan + s_delta (or s alone)."""
        if self.use_spike_slab:
            d_m = params[f"{prefix}_m"]
            d_2 = self._ss_second_moment(params[f"{prefix}_sm"], params[f"{prefix}_sp"], params[f"{prefix}_pip"])
        else:
            d_m = params[f"{prefix}_m"]
            d_2 = self._second_moment(params[f"{prefix}_m"], params[f"{prefix}_p"])

        if not self.pool_samples:
            return d_m, d_2

        if self.use_spike_slab:
            p_m = params[f"{prefix}_pan_m"][:, None]
            p_2 = self._ss_second_moment(
                params[f"{prefix}_pan_sm"], params[f"{prefix}_pan_sp"], params[f"{prefix}_pan_pip"]
            )[:, None]
        else:
            p_m = params[f"{prefix}_pan_m"][:, None]
            p_2 = self._second_moment(params[f"{prefix}_pan_m"], params[f"{prefix}_pan_p"])[:, None]

        # Independent under mean-field q: E[(p + d)^2] = E[p^2] + 2 E[p]E[d] + E[d^2]
        tot_m = p_m + d_m
        tot_2 = p_2 + 2.0 * p_m * d_m + d_2
        return tot_m, tot_2

    def _compute_mean_and_var(
        self, params: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        N, L = self.data.D.shape
        pred = np.zeros((N, L), dtype=np.float64)
        var = np.zeros((N, L), dtype=np.float64)

        x_m, x_2 = params["x_m"], self._second_moment(params["x_m"], params["x_p"])
        y_m, y_2 = params["y_m"], self._second_moment(params["y_m"], params["y_p"])
        for rows, gi, ai in self._slots_1:
            if rows.size == 0:
                continue
            tm = x_m[gi, None] * y_m[ai]
            t2 = x_2[gi, None] * y_2[ai]
            pred[rows] += tm
            var[rows] += t2 - tm * tm

        if self.include_2way:
            r2_m, r2_2 = params["r2_m"], self._second_moment(params["r2_m"], params["r2_p"])
            s2_m, s2_2 = self._s_moments(params, "s2")
            for rows, gp, ap in self._slots_2:
                if rows.size == 0:
                    continue
                tm = r2_m[gp, None] * s2_m[ap]
                t2 = r2_2[gp, None] * s2_2[ap]
                pred[rows] += tm
                var[rows] += t2 - tm * tm

        rows3, gt, at = self._slot_3
        if rows3.size > 0:
            r3_m, r3_2 = params["r3_m"], self._second_moment(params["r3_m"], params["r3_p"])
            s3_m, s3_2 = self._s_moments(params, "s3")
            tm = r3_m[gt, None] * s3_m[at]
            t2 = r3_2[gt, None] * s3_2[at]
            pred[rows3] += tm
            var[rows3] += t2 - tm * tm

        return pred, np.maximum(var, 0.0)

    def _update_efficacy_vector(
        self,
        pred: np.ndarray,
        var: np.ndarray,
        w_obs: np.ndarray,
        target: np.ndarray,
        adj: list[tuple[np.ndarray, np.ndarray]],
        u_m: np.ndarray,
        u_p: np.ndarray,
        v_m: np.ndarray,
        v_2: np.ndarray,
        prior_mu: float,
        prior_tau: float,
    ) -> None:
        """Exact sequential CAVI update for sample-independent efficacy vector `u`."""
        K = u_m.size
        if K == 0:
            return
        for i in range(K):
            rows, vi = adj[i]
            old_m = u_m[i]
            old_p = u_p[i]
            old_2 = old_m * old_m + (1.0 / old_p if np.isfinite(old_p) else 0.0)

            if rows.size == 0:
                new_p = prior_tau
                new_m = prior_mu
            else:
                vm = v_m[vi]
                v2 = v_2[vi]
                t_old = old_m * vm
                res_wo = target[rows] - (pred[rows] - t_old)
                w = w_obs[rows]
                num = float(np.sum(w * vm * res_wo))
                den = float(np.sum(w * v2))
                new_p = prior_tau + den
                new_m = (prior_tau * prior_mu + num) / new_p

                new_2 = new_m * new_m + 1.0 / new_p
                t_new = new_m * vm
                pred[rows] += t_new - t_old
                var[rows] += (new_2 * v2 - t_new * t_new) - (old_2 * v2 - t_old * t_old)

            u_m[i] = new_m
            u_p[i] = new_p

    def _update_gaussian_matrix(
        self,
        pred: np.ndarray,
        var: np.ndarray,
        w_obs: np.ndarray,
        target: np.ndarray,
        adj: list[tuple[np.ndarray, np.ndarray]],
        u_m: np.ndarray,
        u_p: np.ndarray,
        v_m: np.ndarray,
        v_p: np.ndarray,
        prior_mu: float,
        prior_tau: float,
        partner_m: np.ndarray | None = None,
        partner_2: np.ndarray | None = None,
    ) -> None:
        """Exact sequential CAVI update for Gaussian matrix `v` (optionally paired with pan-sample `partner`)."""
        G = v_m.shape[0]
        if G == 0:
            return
        u_2 = self._second_moment(u_m, u_p)

        for g in range(G):
            rows, ui = adj[g]
            old_m = v_m[g].copy()
            old_p = v_p[g].copy()
            old_2 = self._second_moment(old_m, old_p)

            if rows.size == 0:
                new_p = np.full(v_m.shape[1], prior_tau, dtype=np.float64)
                new_m = np.full(v_m.shape[1], prior_mu, dtype=np.float64)
            else:
                um = u_m[ui, None]
                u2 = u_2[ui, None]
                if partner_m is None:
                    tot_old_m = old_m[None, :]
                    tot_old_2 = old_2[None, :]
                else:
                    pm = partner_m[g]
                    p2 = partner_2[g]
                    tot_old_m = pm + old_m[None, :]
                    tot_old_2 = p2 + 2.0 * pm * old_m[None, :] + old_2[None, :]

                t_old = um * tot_old_m
                # Residual excluding only the `v` part:
                # D - (pred - u * old_m) = (D - pred) + u * old_m
                # Careful: when partner is present, E[u^2 * partner * v] couples via Var(u)!
                # Specifically, E[u * (p + v)] = um * p + um * v,
                # and E[u^2 * (p + v)^2] = u2 * (p^2 + 2 p v + v^2).
                # So the linear coefficient on v in -0.5 * E[(D - pred_other - u*(p+v))^2] is:
                #   num = sum w * (um * (D - pred_wo_total) - u2 * p)
                #       = sum w * (um * (D - pred + um * (p + old_m)) - u2 * p)
                res_wo_tot = target[rows] - (pred[rows] - t_old)
                w = w_obs[rows]
                if partner_m is None:
                    num = np.sum(w * um * res_wo_tot, axis=0)
                else:
                    num = np.sum(w * (um * res_wo_tot - u2 * partner_m[g]), axis=0)
                den = np.sum(w * u2, axis=0)
                new_p = prior_tau + den
                new_m = (prior_tau * prior_mu + num) / new_p
                new_2 = new_m * new_m + 1.0 / new_p

                if partner_m is None:
                    tot_new_m = new_m[None, :]
                    tot_new_2 = new_2[None, :]
                else:
                    pm = partner_m[g]
                    p2 = partner_2[g]
                    tot_new_m = pm + new_m[None, :]
                    tot_new_2 = p2 + 2.0 * pm * new_m[None, :] + new_2[None, :]

                t_new = um * tot_new_m
                pred[rows] += t_new - t_old
                var[rows] += (u2 * tot_new_2 - t_new * t_new) - (u2 * tot_old_2 - t_old * t_old)

            v_m[g] = new_m
            v_p[g] = new_p

    def _update_gaussian_pan_vector(
        self,
        pred: np.ndarray,
        var: np.ndarray,
        w_obs: np.ndarray,
        target: np.ndarray,
        adj: list[tuple[np.ndarray, np.ndarray]],
        u_m: np.ndarray,
        u_p: np.ndarray,
        pan_m: np.ndarray,
        pan_p: np.ndarray,
        delta_m: np.ndarray,
        delta_2: np.ndarray,
        prior_tau: float,
    ) -> None:
        """Exact sequential CAVI update for shared pan-cell-line Gaussian vector `pan`."""
        G = pan_m.size
        if G == 0:
            return
        u_2 = self._second_moment(u_m, u_p)

        for g in range(G):
            rows, ui = adj[g]
            old_m = float(pan_m[g])
            old_p = float(pan_p[g])
            old_2 = old_m * old_m + 1.0 / old_p

            if rows.size == 0:
                new_p = prior_tau
                new_m = 0.0
            else:
                um = u_m[ui, None]
                u2 = u_2[ui, None]
                dm = delta_m[g][None, :]
                d2 = delta_2[g][None, :]

                tot_old_m = old_m + dm
                tot_old_2 = old_2 + 2.0 * old_m * dm + d2
                t_old = um * tot_old_m
                res_wo_tot = target[rows] - (pred[rows] - t_old)
                w = w_obs[rows]

                num = float(np.sum(w * (um * res_wo_tot - u2 * dm)))
                den = float(np.sum(w * u2))
                new_p = prior_tau + den
                new_m = num / new_p
                new_2 = new_m * new_m + 1.0 / new_p

                tot_new_m = new_m + dm
                tot_new_2 = new_2 + 2.0 * new_m * dm + d2
                t_new = um * tot_new_m
                pred[rows] += t_new - t_old
                var[rows] += (u2 * tot_new_2 - t_new * t_new) - (u2 * tot_old_2 - t_old * t_old)

            pan_m[g] = new_m
            pan_p[g] = new_p

    def _update_collapsed_ss_matrix(
        self,
        pred: np.ndarray,
        var: np.ndarray,
        w_obs: np.ndarray,
        target: np.ndarray,
        adj: list[tuple[np.ndarray, np.ndarray]],
        u_m: np.ndarray,
        u_p: np.ndarray,
        v_m: np.ndarray,
        v_p: np.ndarray,
        v_sm: np.ndarray,
        v_sp: np.ndarray,
        v_pip: np.ndarray,
        pi: float,
        tau_slab: float,
        partner_m: np.ndarray | None = None,
        partner_2: np.ndarray | None = None,
    ) -> None:
        """Exact Carbonetto–Stephens collapsed spike-and-slab update for matrix `v`."""
        G = v_m.shape[0]
        if G == 0:
            return
        u_2 = self._second_moment(u_m, u_p)
        eps = 1e-12
        pi_c = float(np.clip(pi, eps, 1.0 - eps))
        logit_pi = float(np.log(pi_c / (1.0 - pi_c)))

        for g in range(G):
            rows, ui = adj[g]
            old_m = v_m[g].copy()
            old_2 = self._ss_second_moment(v_sm[g], v_sp[g], v_pip[g])

            if rows.size == 0:
                new_sp = np.full(v_m.shape[1], tau_slab, dtype=np.float64)
                new_sm = np.zeros(v_m.shape[1], dtype=np.float64)
                new_pip = np.full(v_m.shape[1], pi_c, dtype=np.float64)
            else:
                um = u_m[ui, None]
                u2 = u_2[ui, None]
                if partner_m is None:
                    tot_old_m = old_m[None, :]
                    tot_old_2 = old_2[None, :]
                else:
                    pm = partner_m[g]
                    p2 = partner_2[g]
                    tot_old_m = pm + old_m[None, :]
                    tot_old_2 = p2 + 2.0 * pm * old_m[None, :] + old_2[None, :]

                t_old = um * tot_old_m
                res_wo_tot = target[rows] - (pred[rows] - t_old)
                w = w_obs[rows]
                if partner_m is None:
                    num = np.sum(w * um * res_wo_tot, axis=0)
                else:
                    num = np.sum(w * (um * res_wo_tot - u2 * partner_m[g]), axis=0)
                den = np.sum(w * u2, axis=0)

                new_sp = tau_slab + den
                new_sm = num / new_sp
                log_bf = 0.5 * np.log(tau_slab / new_sp) + 0.5 * new_sp * (new_sm * new_sm)
                new_pip = _sigmoid(logit_pi + log_bf)

                new_m = new_pip * new_sm
                new_2 = new_pip * (new_sm * new_sm + 1.0 / new_sp)

                if partner_m is None:
                    tot_new_m = new_m[None, :]
                    tot_new_2 = new_2[None, :]
                else:
                    pm = partner_m[g]
                    p2 = partner_2[g]
                    tot_new_m = pm + new_m[None, :]
                    tot_new_2 = p2 + 2.0 * pm * new_m[None, :] + new_2[None, :]

                t_new = um * tot_new_m
                pred[rows] += t_new - t_old
                var[rows] += (u2 * tot_new_2 - t_new * t_new) - (u2 * tot_old_2 - t_old * t_old)

            v_sm[g] = new_sm
            v_sp[g] = new_sp
            v_pip[g] = new_pip
            v_m[g] = new_pip * new_sm
            v_p[g] = new_sp

    def _update_collapsed_ss_pan_vector(
        self,
        pred: np.ndarray,
        var: np.ndarray,
        w_obs: np.ndarray,
        target: np.ndarray,
        adj: list[tuple[np.ndarray, np.ndarray]],
        u_m: np.ndarray,
        u_p: np.ndarray,
        pan_m: np.ndarray,
        pan_p: np.ndarray,
        pan_sm: np.ndarray,
        pan_sp: np.ndarray,
        pan_pip: np.ndarray,
        delta_m: np.ndarray,
        delta_2: np.ndarray,
        pi: float,
        tau_slab: float,
    ) -> None:
        """Exact Carbonetto–Stephens collapsed spike-and-slab update for pan-sample vector."""
        G = pan_m.size
        if G == 0:
            return
        u_2 = self._second_moment(u_m, u_p)
        eps = 1e-12
        pi_c = float(np.clip(pi, eps, 1.0 - eps))
        logit_pi = float(np.log(pi_c / (1.0 - pi_c)))

        for g in range(G):
            rows, ui = adj[g]
            old_m = float(pan_m[g])
            old_2 = float(pan_pip[g] * (pan_sm[g] * pan_sm[g] + 1.0 / pan_sp[g]))

            if rows.size == 0:
                new_sp = tau_slab
                new_sm = 0.0
                new_pip = pi_c
            else:
                um = u_m[ui, None]
                u2 = u_2[ui, None]
                dm = delta_m[g][None, :]
                d2 = delta_2[g][None, :]

                tot_old_m = old_m + dm
                tot_old_2 = old_2 + 2.0 * old_m * dm + d2
                t_old = um * tot_old_m
                res_wo_tot = target[rows] - (pred[rows] - t_old)
                w = w_obs[rows]

                num = float(np.sum(w * (um * res_wo_tot - u2 * dm)))
                den = float(np.sum(w * u2))
                new_sp = tau_slab + den
                new_sm = num / new_sp
                log_bf = 0.5 * float(np.log(tau_slab / new_sp)) + 0.5 * new_sp * (new_sm * new_sm)
                new_pip = float(_sigmoid(np.array(logit_pi + log_bf)))

                new_m = new_pip * new_sm
                new_2 = new_pip * (new_sm * new_sm + 1.0 / new_sp)

                tot_new_m = new_m + dm
                tot_new_2 = new_2 + 2.0 * new_m * dm + d2
                t_new = um * tot_new_m
                pred[rows] += t_new - t_old
                var[rows] += (u2 * tot_new_2 - t_new * t_new) - (u2 * tot_old_2 - t_old * t_old)

            pan_sm[g] = new_sm
            pan_sp[g] = new_sp
            pan_pip[g] = new_pip
            pan_m[g] = new_pip * new_sm
            pan_p[g] = new_sp

    def _soft_floor(self, mu: np.ndarray) -> np.ndarray:
        v0 = self._v0
        mu_c = np.clip(mu, -30.0, 30.0)
        return np.log2(v0 + (1.0 - v0) * np.exp2(mu_c))

    def _soft_floor_deriv(self, mu: np.ndarray) -> np.ndarray:
        v0 = self._v0
        mu_c = np.clip(mu, -30.0, 30.0)
        p = np.exp2(mu_c)
        num = (1.0 - v0) * p
        return np.clip(num / (v0 + num), 1e-3, 1.0)

    def _update_eb_precision(self, mean: np.ndarray, prec: np.ndarray, prior_mu: float) -> float:
        if mean.size == 0:
            return self.eb_max_prec
        e_sq = (mean - prior_mu) ** 2 + np.where(np.isfinite(prec), 1.0 / prec, 0.0)
        denom = float(np.sum(e_sq))
        if denom <= 0.0:
            return self.eb_max_prec
        return float(np.clip(float(mean.size) / denom, self.eb_min_prec, self.eb_max_prec))

    def _update_eb_slab_precision(
        self, slab_m: np.ndarray, slab_p: np.ndarray, pip: np.ndarray, fallback: float
    ) -> float:
        w_sum = float(np.sum(pip))
        if w_sum < 1e-3:
            return fallback
        e_sq = float(np.sum(pip * (slab_m * slab_m + 1.0 / slab_p)))
        if e_sq <= 0.0:
            return fallback
        return float(np.clip(w_sum / e_sq, self.eb_min_prec, 1e3))

    def _expected_err2(self, pred: np.ndarray, var: np.ndarray) -> np.ndarray:
        D = self.data.D
        if self.saturation_floor is None:
            return ((D - pred) ** 2 + np.maximum(var, 0.0)) * self._mask_f
        g = self._soft_floor(pred)
        dg = self._soft_floor_deriv(pred)
        return ((D - g) ** 2 + (dg * dg) * np.maximum(var, 0.0)) * self._mask_f

    def _compute_elbo(
        self,
        params: dict[str, np.ndarray],
        pred: np.ndarray,
        var: np.ndarray,
        prior_taus: dict[str, float],
        prior_pis: dict[str, float],
    ) -> float:
        p = self.priors
        M = self._mask_f
        n_l = self._n_obs_per_sample

        err2 = self._expected_err2(pred, var)
        alpha = params["tau_a"]
        beta = params["tau_b"]
        e_tau = alpha / beta
        e_log_tau = digamma(alpha) - np.log(beta)

        if self.student_t_df is not None:
            lam_m = params["lam_m"]
            e_log_lam = digamma(params["lam_a"]) - np.log(params["lam_b"])
            sse = (lam_m * err2).sum(axis=0)
            ll = float(
                np.sum(0.5 * n_l * (e_log_tau - np.log(2.0 * np.pi)) - 0.5 * e_tau * sse)
                + 0.5 * np.sum(e_log_lam * M)
            )
            half_nu = 0.5 * self.student_t_df
            kl_lam = _gamma_kl(params["lam_a"], params["lam_b"], half_nu, half_nu, mask=M)
        else:
            sse = err2.sum(axis=0)
            ll = float(np.sum(0.5 * n_l * (e_log_tau - np.log(2.0 * np.pi)) - 0.5 * e_tau * sse))
            kl_lam = 0.0

        kl = _gaussian_kl(params["y_m"], params["y_p"], p.mu_y, prior_taus["y"])
        if self.use_spike_slab:
            kl += _collapsed_ss_kl(
                params["s3_sm"], params["s3_sp"], params["s3_pip"],
                prior_pis["s3"], prior_taus["slab_s3"],
            )
            if self.pool_samples:
                kl += _collapsed_ss_kl(
                    params["s3_pan_sm"], params["s3_pan_sp"], params["s3_pan_pip"],
                    prior_pis["pan_s3"], prior_taus["slab_pan_s3"],
                )
            if self.include_2way:
                kl += _collapsed_ss_kl(
                    params["s2_sm"], params["s2_sp"], params["s2_pip"],
                    prior_pis["s2"], prior_taus["slab_s2"],
                )
                if self.pool_samples:
                    kl += _collapsed_ss_kl(
                        params["s2_pan_sm"], params["s2_pan_sp"], params["s2_pan_pip"],
                        prior_pis["pan_s2"], prior_taus["slab_pan_s2"],
                    )
        else:
            kl += _gaussian_kl(params["s3_m"], params["s3_p"], p.mu_s3, prior_taus["s3"])
            if self.pool_samples:
                kl += _gaussian_kl(params["s3_pan_m"], params["s3_pan_p"], 0.0, prior_taus["pan_s3"])
            if self.include_2way:
                kl += _gaussian_kl(params["s2_m"], params["s2_p"], p.mu_s2, prior_taus["s2"])
                if self.pool_samples:
                    kl += _gaussian_kl(params["s2_pan_m"], params["s2_pan_p"], 0.0, prior_taus["pan_s2"])

        if self.fit_efficacy:
            kl += _gaussian_kl(params["x_m"], params["x_p"], p.mu_x, prior_taus["x"])
            kl += _gaussian_kl(params["r3_m"], params["r3_p"], p.mu_r3, prior_taus["r3"])
            if self.include_2way:
                kl += _gaussian_kl(params["r2_m"], params["r2_p"], p.mu_r2, prior_taus["r2"])

        kl += _gamma_kl(alpha, beta, p.alpha_tau, p.beta_tau) + kl_lam
        return ll - kl

    def fit(self, max_iter: int = 100, tol: float = 1e-4) -> FitResult:
        """Run exact sequential mean-field CAVI until ELBO change is below ``tol``."""
        p = self.priors
        params = self._init_params()
        pred, var = self._compute_mean_and_var(params)

        prior_taus: dict[str, float] = {
            "x": p.tau_x,
            "y": p.tau_y,
            "r2": p.tau_r2,
            "s2": p.tau_s2,
            "pan_s2": p.tau_s2,
            "r3": p.tau_r3,
            "s3": p.tau_s3,
            "pan_s3": p.tau_s3,
            "slab_s2": p.tau_slab,
            "slab_pan_s2": p.tau_slab,
            "slab_s3": p.tau_slab,
            "slab_pan_s3": p.tau_slab,
        }
        prior_pis: dict[str, float] = {
            "s2": p.pi_s2,
            "pan_s2": p.pi_pan_s2,
            "s3": p.pi_s3,
            "pan_s3": p.pi_pan_s3,
        }

        def _calc_mae() -> float:
            pred_obs = pred if self.saturation_floor is None else self._soft_floor(pred)
            return float(
                np.sum(np.abs(self.data.D - pred_obs) * self._mask_f)
                / np.maximum(np.sum(self._mask_f), 1.0)
            )

        elbo_history = [self._compute_elbo(params, pred, var, prior_taus, prior_pis)]
        mae_history = [_calc_mae()]

        converged = False
        n_iter = 0

        for it in range(1, max_iter + 1):
            n_iter = it
            tau = params["tau_a"] / params["tau_b"]

            if self.saturation_floor is None:
                target = self.data.D
                w_obs = self._mask_f * tau[None, :]
            else:
                dg = self._soft_floor_deriv(pred)
                target = pred + (self.data.D - self._soft_floor(pred)) / dg
                w_obs = self._mask_f * tau[None, :] * (dg * dg)

            if self.student_t_df is not None:
                w_obs = w_obs * params["lam_m"]

            # 1-way updates
            self._update_gaussian_matrix(
                pred, var, w_obs, target, self._adj_y,
                params["x_m"], params["x_p"],
                params["y_m"], params["y_p"],
                p.mu_y, prior_taus["y"],
            )
            if self.fit_efficacy:
                y_2 = self._second_moment(params["y_m"], params["y_p"])
                self._update_efficacy_vector(
                    pred, var, w_obs, target, self._adj_x,
                    params["x_m"], params["x_p"],
                    params["y_m"], y_2,
                    p.mu_x, prior_taus["x"],
                )

            # 2-way updates (Model B / Model C)
            if self.include_2way:
                if self.pool_samples:
                    d2_2 = (
                        self._ss_second_moment(params["s2_sm"], params["s2_sp"], params["s2_pip"])
                        if self.use_spike_slab
                        else self._second_moment(params["s2_m"], params["s2_p"])
                    )
                    if self.use_spike_slab:
                        self._update_collapsed_ss_pan_vector(
                            pred, var, w_obs, target, self._adj_s2,
                            params["r2_m"], params["r2_p"],
                            params["s2_pan_m"], params["s2_pan_p"],
                            params["s2_pan_sm"], params["s2_pan_sp"], params["s2_pan_pip"],
                            params["s2_m"], d2_2,
                            prior_pis["pan_s2"], prior_taus["slab_pan_s2"],
                        )
                    else:
                        self._update_gaussian_pan_vector(
                            pred, var, w_obs, target, self._adj_s2,
                            params["r2_m"], params["r2_p"],
                            params["s2_pan_m"], params["s2_pan_p"],
                            params["s2_m"], d2_2,
                            prior_taus["pan_s2"],
                        )
                    p2_m = params["s2_pan_m"]
                    p2_2 = (
                        self._ss_second_moment(params["s2_pan_sm"], params["s2_pan_sp"], params["s2_pan_pip"])
                        if self.use_spike_slab
                        else self._second_moment(params["s2_pan_m"], params["s2_pan_p"])
                    )
                else:
                    p2_m, p2_2 = None, None

                if self.use_spike_slab:
                    self._update_collapsed_ss_matrix(
                        pred, var, w_obs, target, self._adj_s2,
                        params["r2_m"], params["r2_p"],
                        params["s2_m"], params["s2_p"],
                        params["s2_sm"], params["s2_sp"], params["s2_pip"],
                        prior_pis["s2"], prior_taus["slab_s2"],
                        partner_m=p2_m, partner_2=p2_2,
                    )
                else:
                    self._update_gaussian_matrix(
                        pred, var, w_obs, target, self._adj_s2,
                        params["r2_m"], params["r2_p"],
                        params["s2_m"], params["s2_p"],
                        p.mu_s2, prior_taus["s2"],
                        partner_m=p2_m, partner_2=p2_2,
                    )

                if self.fit_efficacy:
                    s2_tot_m, s2_tot_2 = self._s_moments(params, "s2")
                    self._update_efficacy_vector(
                        pred, var, w_obs, target, self._adj_r2,
                        params["r2_m"], params["r2_p"],
                        s2_tot_m, s2_tot_2,
                        p.mu_r2, prior_taus["r2"],
                    )

            # 3-way updates
            if self.pool_samples:
                d3_2 = (
                    self._ss_second_moment(params["s3_sm"], params["s3_sp"], params["s3_pip"])
                    if self.use_spike_slab
                    else self._second_moment(params["s3_m"], params["s3_p"])
                )
                if self.use_spike_slab:
                    self._update_collapsed_ss_pan_vector(
                        pred, var, w_obs, target, self._adj_s3,
                        params["r3_m"], params["r3_p"],
                        params["s3_pan_m"], params["s3_pan_p"],
                        params["s3_pan_sm"], params["s3_pan_sp"], params["s3_pan_pip"],
                        params["s3_m"], d3_2,
                        prior_pis["pan_s3"], prior_taus["slab_pan_s3"],
                    )
                else:
                    self._update_gaussian_pan_vector(
                        pred, var, w_obs, target, self._adj_s3,
                        params["r3_m"], params["r3_p"],
                        params["s3_pan_m"], params["s3_pan_p"],
                        params["s3_m"], d3_2,
                        prior_taus["pan_s3"],
                    )
                p3_m = params["s3_pan_m"]
                p3_2 = (
                    self._ss_second_moment(params["s3_pan_sm"], params["s3_pan_sp"], params["s3_pan_pip"])
                    if self.use_spike_slab
                    else self._second_moment(params["s3_pan_m"], params["s3_pan_p"])
                )
            else:
                p3_m, p3_2 = None, None

            if self.use_spike_slab:
                self._update_collapsed_ss_matrix(
                    pred, var, w_obs, target, self._adj_s3,
                    params["r3_m"], params["r3_p"],
                    params["s3_m"], params["s3_p"],
                    params["s3_sm"], params["s3_sp"], params["s3_pip"],
                    prior_pis["s3"], prior_taus["slab_s3"],
                    partner_m=p3_m, partner_2=p3_2,
                )
            else:
                self._update_gaussian_matrix(
                    pred, var, w_obs, target, self._adj_s3,
                    params["r3_m"], params["r3_p"],
                    params["s3_m"], params["s3_p"],
                    p.mu_s3, prior_taus["s3"],
                    partner_m=p3_m, partner_2=p3_2,
                )

            if self.fit_efficacy:
                s3_tot_m, s3_tot_2 = self._s_moments(params, "s3")
                self._update_efficacy_vector(
                    pred, var, w_obs, target, self._adj_r3,
                    params["r3_m"], params["r3_p"],
                    s3_tot_m, s3_tot_2,
                    p.mu_r3, prior_taus["r3"],
                )

            # Empirical Bayes hyperparameter M-step (exact ELBO maximization)
            if self.empirical_bayes:
                prior_taus["y"] = self._update_eb_precision(params["y_m"], params["y_p"], p.mu_y)
                if self.use_spike_slab:
                    if params["s3_pip"].size > 0:
                        prior_pis["s3"] = float(np.clip(np.mean(params["s3_pip"]), 1e-4, 0.99))
                        prior_taus["slab_s3"] = self._update_eb_slab_precision(
                            params["s3_sm"], params["s3_sp"], params["s3_pip"], prior_taus["slab_s3"]
                        )
                    if self.pool_samples and params["s3_pan_pip"].size > 0:
                        prior_pis["pan_s3"] = float(np.clip(np.mean(params["s3_pan_pip"]), 1e-4, 0.99))
                        prior_taus["slab_pan_s3"] = self._update_eb_slab_precision(
                            params["s3_pan_sm"], params["s3_pan_sp"], params["s3_pan_pip"],
                            prior_taus["slab_pan_s3"],
                        )
                    if self.include_2way and params["s2_pip"].size > 0:
                        prior_pis["s2"] = float(np.clip(np.mean(params["s2_pip"]), 1e-4, 0.99))
                        prior_taus["slab_s2"] = self._update_eb_slab_precision(
                            params["s2_sm"], params["s2_sp"], params["s2_pip"], prior_taus["slab_s2"]
                        )
                        if self.pool_samples and params["s2_pan_pip"].size > 0:
                            prior_pis["pan_s2"] = float(np.clip(np.mean(params["s2_pan_pip"]), 1e-4, 0.99))
                            prior_taus["slab_pan_s2"] = self._update_eb_slab_precision(
                                params["s2_pan_sm"], params["s2_pan_sp"], params["s2_pan_pip"],
                                prior_taus["slab_pan_s2"],
                            )
                else:
                    prior_taus["s3"] = self._update_eb_precision(params["s3_m"], params["s3_p"], p.mu_s3)
                    if self.pool_samples:
                        prior_taus["pan_s3"] = self._update_eb_precision(
                            params["s3_pan_m"], params["s3_pan_p"], 0.0
                        )
                    if self.include_2way:
                        prior_taus["s2"] = self._update_eb_precision(params["s2_m"], params["s2_p"], p.mu_s2)
                        if self.pool_samples:
                            prior_taus["pan_s2"] = self._update_eb_precision(
                                params["s2_pan_m"], params["s2_pan_p"], 0.0
                            )

            # Observation noise updates (Student-t scale + per-sample Gamma precision)
            err2 = self._expected_err2(pred, var)
            if self.student_t_df is not None:
                half_nu = 0.5 * self.student_t_df
                params["lam_a"][:] = half_nu + 0.5
                params["lam_b"] = half_nu + 0.5 * tau[None, :] * err2
                params["lam_m"] = np.where(self.data.mask, params["lam_a"] / params["lam_b"], 1.0)
                sse = (params["lam_m"] * err2).sum(axis=0)
            else:
                sse = err2.sum(axis=0)

            params["tau_a"] = p.alpha_tau + 0.5 * self._n_obs_per_sample
            params["tau_b"] = p.beta_tau + 0.5 * sse

            elbo = self._compute_elbo(params, pred, var, prior_taus, prior_pis)
            mae = _calc_mae()
            elbo_history.append(elbo)
            mae_history.append(mae)

            if abs(elbo_history[-1] - elbo_history[-2]) < tol:
                converged = True
                break

        # Combine pan + delta into total effective s2 / s3 means for convenience
        s3_tot_m = params["s3_m"] + (params["s3_pan_m"][:, None] if self.pool_samples else 0.0)
        s2_tot_m = (
            params["s2_m"] + (params["s2_pan_m"][:, None] if self.pool_samples else 0.0)
            if self.include_2way
            else None
        )

        # Effective PIP when pooled: P(z_pan = 1 OR z_delta = 1) = 1 - (1 - pip_pan)(1 - pip_delta)
        if self.use_spike_slab:
            if self.pool_samples:
                s3_eff_pip = 1.0 - (1.0 - params["s3_pan_pip"][:, None]) * (1.0 - params["s3_pip"])
                s2_eff_pip = (
                    1.0 - (1.0 - params["s2_pan_pip"][:, None]) * (1.0 - params["s2_pip"])
                    if self.include_2way
                    else None
                )
            else:
                s3_eff_pip = params["s3_pip"]
                s2_eff_pip = params["s2_pip"] if self.include_2way else None
        else:
            s3_eff_pip = None
            s2_eff_pip = None

        return FitResult(
            model_name=self.model_name,
            x_mean=params["x_m"],
            x_prec=params["x_p"],
            y_mean=params["y_m"],
            y_prec=params["y_p"],
            r3_mean=params["r3_m"],
            r3_prec=params["r3_p"],
            s3_mean=s3_tot_m,
            s3_prec=params["s3_p"],
            tau_alpha=params["tau_a"],
            tau_beta=params["tau_b"],
            elbo_history=elbo_history,
            mae_history=mae_history,
            converged=converged,
            n_iter=n_iter,
            r2_mean=params.get("r2_m"),
            r2_prec=params.get("r2_p"),
            s2_mean=s2_tot_m,
            s2_prec=params.get("s2_p"),
            s2_pip=s2_eff_pip,
            s3_pip=s3_eff_pip,
            s2_pan_mean=params.get("s2_pan_m"),
            s2_pan_prec=params.get("s2_pan_p"),
            s2_pan_pip=params.get("s2_pan_pip") if (self.use_spike_slab and self.pool_samples and self.include_2way) else None,
            s3_pan_mean=params.get("s3_pan_m"),
            s3_pan_prec=params.get("s3_pan_p"),
            s3_pan_pip=params.get("s3_pan_pip") if (self.use_spike_slab and self.pool_samples) else None,
            obs_weight=params.get("lam_m"),
            learned_taus=dict(prior_taus),
            learned_pis=dict(prior_pis) if self.use_spike_slab else None,
        )


class ModelA(_BaseCAVIModel):
    """Fixed GEMINI-style 3-way model (1-way + 3-way, no explicit 2-way terms)."""

    model_name = "ModelA"
    include_2way = False
    use_spike_slab = False


class ModelB(_BaseCAVIModel):
    """Hierarchical 3-way model (1-way + 2-way + 3-way terms, Gaussian priors)."""

    model_name = "ModelB"
    include_2way = True
    use_spike_slab = False


class ModelC(_BaseCAVIModel):
    """Hierarchical 3-way model with exact collapsed (Carbonetto-Stephens) spike-and-slab priors."""

    model_name = "ModelC"
    include_2way = True
    use_spike_slab = True
