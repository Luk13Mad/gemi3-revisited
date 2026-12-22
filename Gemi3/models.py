"""Mean-field Variational Bayes (CAVI) models for 3-way combinatorial CRISPR screens.

Two models are provided on top of the exact same integer-indexed CAVI engine:

- **ModelA** (Fixed GEMINI-style 3-way model):
      D_{n,l} ~ N(sum_k a1_{n,k} x_{g_k} y_{a_k,l}
                  + a3_n r3_{t3} s3_{c3,l},  tau_l^{-1})

- **ModelB** (Hierarchical 1-way + 2-way + 3-way model):
      D_{n,l} ~ N(sum_k a1_{n,k} x_{g_k} y_{a_k,l}
                  + sum_p a2_{n,p} r2_{t2_p} s2_{c2_p,l}
                  + a3_n r3_{t3} s3_{c3,l},  tau_l^{-1})

Unlike the legacy implementation, both models:
1. Compute exact second moments ``E[theta^2] = mu^2 + 1 / precision``.
2. Update per-sample noise precision ``tau_l`` from fixed Gamma priors
   ``(alpha_0, beta_0)`` using the exact expected squared residual.
3. Track and stop on the exact Evidence Lower Bound (ELBO), which is
   guaranteed to be monotonically non-decreasing under CAVI.
4. Use dense integer index arrays instead of string hashing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln

from .data import ScreenData


@dataclass(frozen=True)
class PriorConfig:
    """Conjugate Gaussian/Gamma prior hyperparameters."""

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

    # Spike-and-slab hyperparameters (used by ModelC)
    tau_spike: float = 500.0
    tau_slab: float = 1.0
    pi_s2: float = 0.1
    pi_s3: float = 0.05

    alpha_tau: float = 1.0
    beta_tau: float = 0.05


@dataclass
class FitResult:
    """Variational posterior summary returned by `ModelA.fit` / `ModelB.fit`."""

    model_name: str
    x_mean: np.ndarray
    x_prec: np.ndarray
    y_mean: np.ndarray
    y_prec: np.ndarray
    r3_mean: np.ndarray
    r3_prec: np.ndarray
    s3_mean: np.ndarray
    s3_prec: np.ndarray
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
    learned_taus: dict[str, float] | None = None
    learned_pis: dict[str, float] | None = None

    @property
    def tau_mean(self) -> np.ndarray:
        return self.tau_alpha / self.tau_beta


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
    alpha: np.ndarray,
    beta: np.ndarray,
    alpha0: float,
    beta0: float,
) -> float:
    """Exact KL(Gamma(alpha, beta) || Gamma(alpha0, beta0)) summed over all samples."""
    return float(
        np.sum(
            (alpha - alpha0) * digamma(alpha)
            - gammaln(alpha)
            + gammaln(alpha0)
            + alpha0 * np.log(beta / beta0)
            + alpha * (beta0 - beta) / beta
        )
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _spike_slab_kl(
    mean: np.ndarray,
    prec: np.ndarray,
    pip: np.ndarray,
    pi: float,
    tau_spike: float,
    tau_slab: float,
) -> float:
    """Exact KL(q(s)q(z) || p(s|z)p(z)) for a continuous Gaussian spike-and-slab prior."""
    eps = 1e-12
    phi = np.clip(pip, eps, 1.0 - eps)
    pi_c = float(np.clip(pi, eps, 1.0 - eps))
    kl_z = phi * np.log(phi / pi_c) + (1.0 - phi) * np.log((1.0 - phi) / (1.0 - pi_c))
    e_s2 = mean * mean + 1.0 / prec
    tau_eff = phi * tau_slab + (1.0 - phi) * tau_spike
    e_log_tau0 = phi * np.log(tau_slab) + (1.0 - phi) * np.log(tau_spike)
    kl_s = 0.5 * (tau_eff * e_s2 - 1.0 + np.log(prec) - e_log_tau0)
    return float(np.sum(kl_z + kl_s))


class _BaseCAVIModel:
    """Shared exact mean-field CAVI engine for 3-way CRISPR screens."""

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
        warmup_iters: int = 5,
    ) -> None:
        self.data = data
        self.priors = priors or PriorConfig()
        self.fit_efficacy = fit_efficacy
        self.empirical_bayes = empirical_bayes
        self.eb_min_prec = eb_min_prec
        self.eb_max_prec = eb_max_prec
        self.saturation_floor = saturation_floor
        self.warmup_iters = max(0, int(warmup_iters))
        if saturation_floor is not None and saturation_floor >= 0:
            raise ValueError(f"saturation_floor must be < 0 (log2 viability floor), got {saturation_floor}")
        self._v0 = float(2.0**saturation_floor) if saturation_floor is not None else 0.0

        # Precompute flat valid-index arrays for fast vectorized coordinate updates.
        self._mask_f = data.mask.astype(np.float64)
        self._n_obs_per_sample = self._mask_f.sum(axis=0)  # (L,)

        # Active mask combined with observation mask:
        # 1-way: list of 3 (row_idx, guide_idx, gene_idx)
        self._slots_1: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for k in range(3):
            rows = np.flatnonzero(data.active_1[:, k])
            self._slots_1.append((rows, data.guide_idx[rows, k], data.gene_idx[rows, k]))

        # 2-way: list of 3 (row_idx, gpair_idx, pair_idx)
        self._slots_2: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for p in range(3):
            rows = np.flatnonzero(data.active_2[:, p])
            self._slots_2.append(
                (rows, data.guide_pair_idx[rows, p], data.gene_pair_idx[rows, p])
            )

        # 3-way: (row_idx, gtriple_idx, triple_idx)
        rows3 = np.flatnonzero(data.active_3)
        self._slot_3 = (rows3, data.guide_triple_idx[rows3], data.gene_triple_idx[rows3])

        # Precompute sequential (Gauss-Seidel) adjacency lists for guaranteed monotonic ELBO.
        self._adj_x = self._build_adj(data.n_guides, self._slots_1, use_first=True)
        self._adj_y = self._build_adj(data.n_genes, self._slots_1, use_first=False)
        if self.include_2way:
            self._adj_r2 = self._build_adj(data.n_guide_pairs, self._slots_2, use_first=True)
            self._adj_s2 = self._build_adj(data.n_pairs, self._slots_2, use_first=False)
        self._adj_r3 = self._build_adj(data.n_guide_triples, [self._slot_3], use_first=True)
        self._adj_s3 = self._build_adj(data.n_triples, [self._slot_3], use_first=False)

    def _init_params(self) -> dict[str, np.ndarray]:
        d = self.data
        p = self.priors
        L = d.n_samples

        # Initialize means smoothly from priors (no random sign flips).
        params: dict[str, np.ndarray] = {
            "x_m": np.full(d.n_guides, p.mu_x, dtype=np.float64),
            "x_p": np.full(d.n_guides, p.tau_x, dtype=np.float64),
            "y_m": np.full((d.n_genes, L), p.mu_y, dtype=np.float64),
            "y_p": np.full((d.n_genes, L), p.tau_y, dtype=np.float64),
            "r3_m": np.full(d.n_guide_triples, p.mu_r3, dtype=np.float64),
            "r3_p": np.full(d.n_guide_triples, p.tau_r3, dtype=np.float64),
            "s3_m": np.full((d.n_triples, L), p.mu_s3, dtype=np.float64),
            "s3_p": np.full((d.n_triples, L), p.tau_s3, dtype=np.float64),
            "tau_a": np.full(L, p.alpha_tau, dtype=np.float64),
            "tau_b": np.full(L, p.beta_tau, dtype=np.float64),
        }

        if not self.fit_efficacy:
            params["x_m"][:] = 1.0
            params["x_p"][:] = np.inf
            params["r3_m"][:] = 1.0
            params["r3_p"][:] = np.inf

        if self.include_2way:
            params["r2_m"] = np.full(d.n_guide_pairs, p.mu_r2, dtype=np.float64)
            params["r2_p"] = np.full(d.n_guide_pairs, p.tau_r2, dtype=np.float64)
            params["s2_m"] = np.full((d.n_pairs, L), p.mu_s2, dtype=np.float64)
            params["s2_p"] = np.full((d.n_pairs, L), p.tau_s2, dtype=np.float64)
            if not self.fit_efficacy:
                params["r2_m"][:] = 1.0
                params["r2_p"][:] = np.inf

        if self.use_spike_slab:
            params["s3_pip"] = np.full((d.n_triples, L), p.pi_s3, dtype=np.float64)
            if self.include_2way:
                params["s2_pip"] = np.full((d.n_pairs, L), p.pi_s2, dtype=np.float64)

        # Initialize tau from raw data variance per sample.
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

    def _compute_mean_and_var(
        self, params: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute posterior predictive mean and variance for every (n, l)."""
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
            s2_m, s2_2 = params["s2_m"], self._second_moment(params["s2_m"], params["s2_p"])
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
            s3_m, s3_2 = params["s3_m"], self._second_moment(params["s3_m"], params["s3_p"])
            tm = r3_m[gt, None] * s3_m[at]
            t2 = r3_2[gt, None] * s3_2[at]
            pred[rows3] += tm
            var[rows3] += t2 - tm * tm

        return pred, np.maximum(var, 0.0)

    @staticmethod
    def _build_adj(
        n_items: int,
        slots: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        use_first: bool,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Build per-index adjacency lists `(row_indices, partner_indices)` for exact CAVI."""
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

    def _update_factor_vector(
        self,
        pred: np.ndarray,
        var: np.ndarray,
        tau: np.ndarray,
        target: np.ndarray,
        w_link: np.ndarray | None,
        adj: list[tuple[np.ndarray, np.ndarray]],
        u_m: np.ndarray,
        u_p: np.ndarray,
        v_m: np.ndarray,
        v_p: np.ndarray,
        prior_mu: float,
        prior_tau: float,
    ) -> None:
        """Exact sequential (Gauss-Seidel) CAVI update for vector `u` given `v`."""
        K = u_m.size
        if K == 0:
            return
        v_2 = self._second_moment(v_m, v_p)
        M = self._mask_f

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
                w_tau = M[rows] * tau[None, :]
                if w_link is not None:
                    w_tau = w_tau * w_link[rows]
                num = float(np.sum(w_tau * vm * res_wo))
                den = float(np.sum(w_tau * v2))
                new_p = prior_tau + den
                new_m = (prior_tau * prior_mu + num) / new_p

                new_2 = new_m * new_m + 1.0 / new_p
                t_new = new_m * vm
                pred[rows] += t_new - t_old
                var[rows] += (new_2 * v2 - t_new * t_new) - (old_2 * v2 - t_old * t_old)

            u_m[i] = new_m
            u_p[i] = new_p

    def _update_factor_matrix(
        self,
        pred: np.ndarray,
        var: np.ndarray,
        tau: np.ndarray,
        target: np.ndarray,
        w_link: np.ndarray | None,
        adj: list[tuple[np.ndarray, np.ndarray]],
        u_m: np.ndarray,
        u_p: np.ndarray,
        v_m: np.ndarray,
        v_p: np.ndarray,
        prior_mu: float,
        prior_tau: float | np.ndarray,
    ) -> None:
        """Exact sequential (Gauss-Seidel) CAVI update for matrix `v` given `u`."""
        G = v_m.shape[0]
        if G == 0:
            return
        u_2 = self._second_moment(u_m, u_p)
        M = self._mask_f
        pt_is_arr = isinstance(prior_tau, np.ndarray)

        for g in range(G):
            rows, ui = adj[g]
            old_m = v_m[g].copy()
            old_p = v_p[g].copy()
            old_2 = self._second_moment(old_m, old_p)
            pt_g = prior_tau[g] if pt_is_arr else prior_tau

            if rows.size == 0:
                new_p = np.full(v_m.shape[1], pt_g, dtype=np.float64) if not pt_is_arr else pt_g.copy()
                new_m = np.full(v_m.shape[1], prior_mu, dtype=np.float64)
            else:
                um = u_m[ui, None]
                u2 = u_2[ui, None]
                t_old = um * old_m[None, :]
                res_wo = target[rows] - (pred[rows] - t_old)
                w_tau = M[rows] * tau[None, :]
                if w_link is not None:
                    w_tau = w_tau * w_link[rows]
                num = np.sum(w_tau * um * res_wo, axis=0)
                den = np.sum(w_tau * u2, axis=0)
                new_p = pt_g + den
                new_m = (pt_g * prior_mu + num) / new_p

                new_2 = new_m * new_m + 1.0 / new_p
                t_new = um * new_m[None, :]
                pred[rows] += t_new - t_old
                var[rows] += (
                    (u2 * new_2[None, :] - t_new * t_new)
                    - (u2 * old_2[None, :] - t_old * t_old)
                )

            v_m[g] = new_m
            v_p[g] = new_p

    @staticmethod
    def _update_pip(
        mean: np.ndarray,
        prec: np.ndarray,
        pi: float,
        tau_spike: float,
        tau_slab: float,
    ) -> np.ndarray:
        """Exact CAVI update for spike-and-slab posterior inclusion probabilities q(z=1)."""
        eps = 1e-12
        pi_c = float(np.clip(pi, eps, 1.0 - eps))
        logit_pi = float(np.log(pi_c / (1.0 - pi_c)))
        e_s2 = mean * mean + 1.0 / prec
        log_odds = logit_pi + 0.5 * float(np.log(tau_slab / tau_spike)) - 0.5 * (tau_slab - tau_spike) * e_s2
        return _sigmoid(log_odds)

    def _soft_floor(self, mu: np.ndarray) -> np.ndarray:
        """Zero-preserving saturating lethality ceiling: log2(v0 + (1 - v0) * 2^mu)."""
        v0 = self._v0
        # Clip exponent to avoid overflow for extreme predictions.
        mu_c = np.clip(mu, -30.0, 30.0)
        return np.log2(v0 + (1.0 - v0) * np.exp2(mu_c))

    def _soft_floor_deriv(self, mu: np.ndarray) -> np.ndarray:
        """Derivative d/dmu of `_soft_floor`, in (0, 1)."""
        v0 = self._v0
        mu_c = np.clip(mu, -30.0, 30.0)
        p = np.exp2(mu_c)
        num = (1.0 - v0) * p
        return np.clip(num / (v0 + num), 1e-3, 1.0)

    def _working_target(self, pred: np.ndarray) -> np.ndarray:
        """Return observed D (linear) or Gauss-Newton pseudo-target (saturating floor)."""
        if self.saturation_floor is None:
            return self.data.D
        g = self._soft_floor(pred)
        dg = self._soft_floor_deriv(pred)
        return pred + (self.data.D - g) / dg

    def _update_eb_precision(
        self,
        mean: np.ndarray,
        prec: np.ndarray,
        prior_mu: float,
    ) -> float:
        """Exact variational EM (Empirical Bayes) update for a Gaussian prior precision.

        Maximizes the ELBO with respect to ``prior_tau``:
            prior_tau* = K / sum_i ((m_i - prior_mu)^2 + 1 / Lambda_i)
        clamped to ``[eb_min_prec, eb_max_prec]`` for numerical stability.
        """
        if mean.size == 0:
            return self.eb_max_prec
        e_sq = (mean - prior_mu) ** 2 + np.where(np.isfinite(prec), 1.0 / prec, 0.0)
        denom = float(np.sum(e_sq))
        if denom <= 0.0:
            return self.eb_max_prec
        val = float(mean.size) / denom
        return float(np.clip(val, self.eb_min_prec, self.eb_max_prec))

    def _compute_elbo(
        self,
        params: dict[str, np.ndarray],
        pred: np.ndarray,
        var: np.ndarray,
        prior_taus: dict[str, float],
        prior_pis: dict[str, float],
    ) -> float:
        p = self.priors
        D = self.data.D
        M = self._mask_f
        n_l = self._n_obs_per_sample

        if self.saturation_floor is None:
            err2 = ((D - pred) ** 2 + np.maximum(var, 0.0)) * M
        else:
            g = self._soft_floor(pred)
            dg = self._soft_floor_deriv(pred)
            # Delta-method expected squared residual under the saturating link.
            err2 = ((D - g) ** 2 + (dg * dg) * np.maximum(var, 0.0)) * M
        sse = err2.sum(axis=0)

        alpha = params["tau_a"]
        beta = params["tau_b"]
        e_tau = alpha / beta
        e_log_tau = digamma(alpha) - np.log(beta)

        ll = float(np.sum(0.5 * n_l * (e_log_tau - np.log(2.0 * np.pi)) - 0.5 * e_tau * sse))

        kl = _gaussian_kl(params["y_m"], params["y_p"], p.mu_y, prior_taus["y"])
        if self.use_spike_slab:
            kl += _spike_slab_kl(
                params["s3_m"], params["s3_p"], params["s3_pip"],
                prior_pis["s3"], p.tau_spike, p.tau_slab,
            )
            if self.include_2way:
                kl += _spike_slab_kl(
                    params["s2_m"], params["s2_p"], params["s2_pip"],
                    prior_pis["s2"], p.tau_spike, p.tau_slab,
                )
        else:
            kl += _gaussian_kl(params["s3_m"], params["s3_p"], p.mu_s3, prior_taus["s3"])
            if self.include_2way:
                kl += _gaussian_kl(params["s2_m"], params["s2_p"], p.mu_s2, prior_taus["s2"])

        if self.fit_efficacy:
            kl += _gaussian_kl(params["x_m"], params["x_p"], p.mu_x, prior_taus["x"])
            kl += _gaussian_kl(params["r3_m"], params["r3_p"], p.mu_r3, prior_taus["r3"])
            if self.include_2way:
                kl += _gaussian_kl(params["r2_m"], params["r2_p"], p.mu_r2, prior_taus["r2"])

        kl += _gamma_kl(alpha, beta, p.alpha_tau, p.beta_tau)
        return ll - kl

    def fit(self, max_iter: int = 100, tol: float = 1e-4) -> FitResult:
        """Run exact mean-field CAVI until ELBO change is below ``tol``."""
        p = self.priors
        params = self._init_params()
        pred, var = self._compute_mean_and_var(params)

        prior_taus: dict[str, float] = {
            "x": p.tau_x,
            "y": p.tau_y,
            "r2": p.tau_r2,
            "s2": p.tau_s2,
            "r3": p.tau_r3,
            "s3": p.tau_s3,
        }
        prior_pis: dict[str, float] = {"s2": p.pi_s2, "s3": p.pi_s3}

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
                w_link = None
            else:
                dg = self._soft_floor_deriv(pred)
                target = pred + (self.data.D - self._soft_floor(pred)) / dg
                w_link = dg * dg

            # 1-way updates
            self._update_factor_matrix(
                pred, var, tau, target, w_link, self._adj_y,
                params["x_m"], params["x_p"],
                params["y_m"], params["y_p"],
                p.mu_y, prior_taus["y"],
            )
            if self.fit_efficacy:
                self._update_factor_vector(
                    pred, var, tau, target, w_link, self._adj_x,
                    params["x_m"], params["x_p"],
                    params["y_m"], params["y_p"],
                    p.mu_x, prior_taus["x"],
                )

            # 2-way updates (Model B / Model C)
            use_ss_now = self.use_spike_slab and (it > self.warmup_iters)
            if self.include_2way:
                if use_ss_now:
                    pt_s2: float | np.ndarray = (
                        params["s2_pip"] * p.tau_slab
                        + (1.0 - params["s2_pip"]) * p.tau_spike
                    )
                else:
                    pt_s2 = p.tau_slab if self.use_spike_slab else prior_taus["s2"]
                self._update_factor_matrix(
                    pred, var, tau, target, w_link, self._adj_s2,
                    params["r2_m"], params["r2_p"],
                    params["s2_m"], params["s2_p"],
                    p.mu_s2, pt_s2,
                )
                if use_ss_now:
                    params["s2_pip"] = self._update_pip(
                        params["s2_m"], params["s2_p"],
                        prior_pis["s2"], p.tau_spike, p.tau_slab,
                    )
                if self.fit_efficacy:
                    self._update_factor_vector(
                        pred, var, tau, target, w_link, self._adj_r2,
                        params["r2_m"], params["r2_p"],
                        params["s2_m"], params["s2_p"],
                        p.mu_r2, prior_taus["r2"],
                    )

            # 3-way updates
            if use_ss_now:
                pt_s3: float | np.ndarray = (
                    params["s3_pip"] * p.tau_slab
                    + (1.0 - params["s3_pip"]) * p.tau_spike
                )
            else:
                pt_s3 = p.tau_slab if self.use_spike_slab else prior_taus["s3"]
            self._update_factor_matrix(
                pred, var, tau, target, w_link, self._adj_s3,
                params["r3_m"], params["r3_p"],
                params["s3_m"], params["s3_p"],
                p.mu_s3, pt_s3,
            )
            if use_ss_now:
                params["s3_pip"] = self._update_pip(
                    params["s3_m"], params["s3_p"],
                    prior_pis["s3"], p.tau_spike, p.tau_slab,
                )
            if self.fit_efficacy:
                self._update_factor_vector(
                    pred, var, tau, target, w_link, self._adj_r3,
                    params["r3_m"], params["r3_p"],
                    params["s3_m"], params["s3_p"],
                    p.mu_r3, prior_taus["r3"],
                )

            # Empirical Bayes hyperparameter updates (exact ELBO M-step)
            if self.empirical_bayes:
                prior_taus["y"] = self._update_eb_precision(params["y_m"], params["y_p"], p.mu_y)
                if self.use_spike_slab:
                    if use_ss_now:
                        if params["s3_pip"].size > 0:
                            prior_pis["s3"] = float(np.clip(np.mean(params["s3_pip"]), 1e-4, 0.99))
                        if self.include_2way and params["s2_pip"].size > 0:
                            prior_pis["s2"] = float(np.clip(np.mean(params["s2_pip"]), 1e-4, 0.99))
                else:
                    prior_taus["s3"] = self._update_eb_precision(params["s3_m"], params["s3_p"], p.mu_s3)
                    if self.include_2way:
                        prior_taus["s2"] = self._update_eb_precision(
                            params["s2_m"], params["s2_p"], p.mu_s2
                        )

            # Precision update (always reset from fixed prior alpha_tau, beta_tau)
            if self.saturation_floor is None:
                err2 = ((self.data.D - pred) ** 2 + np.maximum(var, 0.0)) * self._mask_f
            else:
                g = self._soft_floor(pred)
                dg = self._soft_floor_deriv(pred)
                err2 = ((self.data.D - g) ** 2 + (dg * dg) * np.maximum(var, 0.0)) * self._mask_f
            params["tau_a"] = p.alpha_tau + 0.5 * self._n_obs_per_sample
            params["tau_b"] = p.beta_tau + 0.5 * err2.sum(axis=0)

            elbo = self._compute_elbo(params, pred, var, prior_taus, prior_pis)
            mae = _calc_mae()
            elbo_history.append(elbo)
            mae_history.append(mae)

            if abs(elbo_history[-1] - elbo_history[-2]) < tol:
                converged = True
                break

        return FitResult(
            model_name=self.model_name,
            x_mean=params["x_m"],
            x_prec=params["x_p"],
            y_mean=params["y_m"],
            y_prec=params["y_p"],
            r3_mean=params["r3_m"],
            r3_prec=params["r3_p"],
            s3_mean=params["s3_m"],
            s3_prec=params["s3_p"],
            tau_alpha=params["tau_a"],
            tau_beta=params["tau_b"],
            elbo_history=elbo_history,
            mae_history=mae_history,
            converged=converged,
            n_iter=n_iter,
            r2_mean=params.get("r2_m"),
            r2_prec=params.get("r2_p"),
            s2_mean=params.get("s2_m"),
            s2_prec=params.get("s2_p"),
            s2_pip=params.get("s2_pip"),
            s3_pip=params.get("s3_pip"),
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
    """Hierarchical 3-way model with continuous Gaussian spike-and-slab priors on s2 and s3."""

    model_name = "ModelC"
    include_2way = True
    use_spike_slab = True
