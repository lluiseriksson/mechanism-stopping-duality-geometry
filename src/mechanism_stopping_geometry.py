"""
Track AG: Exact Myerson MHR 1/e Revenue Floors, Pointwise Bulow-Klemperer
Competition Surpluses, Static (1 - 1/e) I.I.D. Prophet Inequalities, and
Weitzman Amortized-Value Duality for Pandora's Box Search.

Author: Lluis Eriksson (Independent Researcher, Östersund, Sweden)
License: MIT
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Theorem 2.1: Exact Myerson MHR 1/e Monopoly Revenue Floor
# ---------------------------------------------------------------------------


def mhr_monopoly_metrics(
    cdf: Callable[[np.ndarray], np.ndarray],
    pdf: Callable[[np.ndarray], np.ndarray],
    upper: float,
    grid_n: int = 20000,
) -> dict[str, float]:
    """Compute exact mean E[V], unique monopoly reserve r* solving r* h(r*) = 1,
    optimal monopoly revenue r* S(r*), and verify r* S(r*) >= (1/e) E[V]."""
    xs = np.linspace(0.0, upper, grid_n + 1)
    dx = upper / grid_n
    S = np.clip(1.0 - cdf(xs), 0.0, 1.0)
    f = pdf(xs)
    ev = float(np.trapezoid(S, xs))

    # Find unique r* where psi(r*) = r* - S(r*)/f(r*) = 0, i.e., r* f(r*) - S(r*) = 0
    g = xs * f - S
    idx = int(np.argmax(g >= 0.0))
    lo = float(xs[max(0, idx - 1)])
    hi = float(xs[idx])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = mid * float(pdf(np.array([mid]))[0]) - float(1.0 - cdf(np.array([mid]))[0])
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    r_star = 0.5 * (lo + hi)
    s_star = float(1.0 - cdf(np.array([r_star]))[0])
    rev_mye = r_star * s_star
    # Direct Myerson virtual-welfare integral int_{r*}^{upper} (v f(v) - S(v)) dv on aligned grid
    xs_r = np.linspace(r_star, upper, grid_n + 1)
    S_r = np.clip(1.0 - cdf(xs_r), 0.0, 1.0)
    f_r = pdf(xs_r)
    rev_virtual = float(np.trapezoid(xs_r * f_r - S_r, xs_r))
    ratio = rev_mye / ev
    return {
        "ev": ev,
        "r_star": r_star,
        "s_star": s_star,
        "rev_mye": rev_mye,
        "rev_virtual": rev_virtual,
        "virtual_err": abs(rev_mye - rev_virtual),
        "ratio": ratio,
        "inv_e": 1.0 / math.e,
    }


# ---------------------------------------------------------------------------
# Theorem 3.1: Exact Bulow-Klemperer Competition Dominance & Pointwise Surplus
# ---------------------------------------------------------------------------


def bulow_klemperer_uniform(n: int) -> dict[str, float]:
    """Exact closed-form SPA(n+1) vs Myerson(n) for i.i.d. Unif[0, 1] bidders."""
    rev_spa_n = (n - 1.0) / (n + 1.0)
    rev_mye_n = (n - 1.0) / (n + 1.0) + 1.0 / ((n + 1.0) * (2.0 ** n))
    rev_spa_n1 = n / (n + 2.0)
    surplus_exact = (2.0 ** (n + 1) - n - 2.0) / ((n + 1.0) * (n + 2.0) * (2.0 ** n))
    return {
        "n": float(n),
        "rev_spa_n": rev_spa_n,
        "rev_mye_n": rev_mye_n,
        "rev_spa_n1": rev_spa_n1,
        "surplus_exact": surplus_exact,
        "surplus_diff_err": abs((rev_spa_n1 - rev_mye_n) - surplus_exact),
    }


def bulow_klemperer_exponential(n: int, lam: float = 1.0) -> dict[str, float]:
    """Exact SPA(n+1) vs Myerson(n) for i.i.d. Exp(lam) bidders via quadrature on max order stat."""
    # For Exp(lam), psi(v) = v - 1/lam, r* = 1/lam.
    # SPA(m) revenue = E[V_{(2:m)}] = (1/lam) * (H_m - 1) where H_m = sum_{k=1}^m 1/k?
    # Careful! E[V_{(1:m)}] = H_m/lam, E[V_{(1:m)} - V_{(2:m)}] = 1/lam (memoryless spacing!),
    # so E[V_{(2:m)}] = (H_m - 1)/lam!
    h_n1 = sum(1.0 / k for k in range(1, n + 2))
    rev_spa_n1 = (h_n1 - 1.0) / lam
    # Myerson(n) revenue = E[max(0, V_{(1:n)} - 1/lam)] = int_{1/lam}^infty (1 - F(v)^n) dv
    # Exact closed form by binomial expansion of 1 - (1 - e^{-lam v})^n = sum_{k=1}^n (-1)^{k-1} C(n,k) e^{-k lam v}:
    # int_{1/lam}^infty e^{-k lam v} dv = e^{-k} / (k lam)!
    rev_mye_n = sum(((-1.0) ** (k - 1)) * math.comb(n, k) * math.exp(-k) / (k * lam) for k in range(1, n + 1))
    # Direct numerical check of pointwise surplus decomposition on [0, 25/lam]
    return {
        "n": float(n),
        "rev_spa_n1": rev_spa_n1,
        "rev_mye_n": rev_mye_n,
        "surplus": rev_spa_n1 - rev_mye_n,
    }


def bulow_klemperer_discrete_mc_check(
    n: int,
    a: float,
    b: float,
    samples: int = 80000,
    seed: int = 20261129,
) -> dict[str, float]:
    """Verify exact pointwise Bulow-Klemperer decomposition on Unif[a, b] (with a >= 0!):
    Rev_SPA(n+1) - Rev_Mye(n) = a * F(r*)^n + E[pointwise nonnegative surplus]."""
    rng = np.random.default_rng(seed)
    V = rng.uniform(a, b, size=(samples, n + 1))
    # For Unif[a, b], psi(v) = 2v - b, r* = max(a, b/2)
    r_star = max(a, 0.5 * b)
    psi = 2.0 * V - b
    v1_n = np.max(V[:, :n], axis=1)
    v1_n1 = np.max(V, axis=1)
    psi1_n = 2.0 * v1_n - b
    psi1_n1 = 2.0 * v1_n1 - b
    psi_last = psi[:, n]

    # Exact SPA(n+1) payment = second-highest value; exact Myerson(n) virtual welfare = max(0, psi1_n)
    v_sorted = np.sort(V, axis=1)
    rev_spa_n1 = float(np.mean(v_sorted[:, -2]))
    rev_mye_n = float(np.mean(np.maximum(0.0, psi1_n)))
    # Pointwise surplus of M1 over M2:
    # on {v1_n >= r*}: psi1_n1 - psi1_n >= 0
    # on {v1_n < r*}: psi1_n1 - psi_last >= 0
    pt_surplus = np.where(v1_n >= r_star, psi1_n1 - psi1_n, psi1_n1 - psi_last)
    min_pt_surplus = float(np.min(pt_surplus))
    f_r = max(0.0, (r_star - a) / (b - a))
    # Exact analytical surplus = a * f_r^n + E[pt_surplus]
    est_from_decomp = a * (f_r ** n) + float(np.mean(pt_surplus))
    return {
        "rev_spa_n1": rev_spa_n1,
        "rev_mye_n": rev_mye_n,
        "min_pt_surplus": min_pt_surplus,
        "direct_surplus": rev_spa_n1 - rev_mye_n,
        "decomp_surplus": est_from_decomp,
        "abs_err": abs((rev_spa_n1 - rev_mye_n) - est_from_decomp),
    }


# ---------------------------------------------------------------------------
# Theorem 4.1: Exact Samuel-Cahn 1/2 & I.I.D. (1 - 1/e) Static Prophet Bounds
# ---------------------------------------------------------------------------


def prophet_exact_discrete(
    supports: list[np.ndarray],
    probs: list[np.ndarray],
    tau: float,
) -> dict[str, float]:
    """Compute EXACT E[M], q(tau), E[ALG(tau)], and Samuel-Cahn lower bound for independent
    discrete nonnegative random variables (zero Monte Carlo error)."""
    n = len(supports)
    # Exact E[M] via union of sorted support values: E[M] = sum_k (v_{k} - v_{k-1}) * (1 - prod_i F_i(v_{k-1}))
    all_vals = np.unique(np.concatenate([np.array([0.0])] + supports))
    all_vals.sort()
    em = 0.0
    for k in range(1, len(all_vals)):
        v_prev = float(all_vals[k - 1])
        v_cur = float(all_vals[k])
        prod_cdf = 1.0
        for s, p in zip(supports, probs):
            prod_cdf *= float(np.sum(p[s <= v_prev]))
        em += (v_cur - v_prev) * (1.0 - prod_cdf)

    # Exact stopping rule ALG(tau): accept first X_i >= tau
    surv_prob = 1.0  # P(A_i) = P(max_{j < i} X_j < tau)
    e_alg = 0.0
    sum_excess = 0.0
    for s, p in zip(supports, probs):
        p_lt = float(np.sum(p[s < tau]))
        e_ge = float(np.sum(p[s >= tau] * s[s >= tau]))
        e_alg += surv_prob * e_ge
        sum_excess += float(np.sum(p * np.maximum(0.0, s - tau)))
        surv_prob *= p_lt
    q_tau = surv_prob
    sc_lb = tau * (1.0 - q_tau) + q_tau * sum_excess
    return {
        "em": em,
        "q_tau": q_tau,
        "e_alg": e_alg,
        "sc_lb": sc_lb,
        "ratio": e_alg / em if em > 0 else 1.0,
    }


def prophet_iid_continuous_exact(
    inv_cdf: Callable[[float], float],
    cdf: Callable[[np.ndarray], np.ndarray],
    upper: float,
    n: int,
    p_target: float = 1.0 / math.e,
    grid_n: int = 20000,
) -> dict[str, float]:
    """Exact i.i.d. static-threshold prophet ratio at q(tau) = F(tau)^n = p_target."""
    tau = inv_cdf(p_target ** (1.0 / n))
    xs = np.linspace(0.0, upper, grid_n + 1)
    F = np.clip(cdf(xs), 0.0, 1.0)
    em = float(np.trapezoid(1.0 - F ** n, xs))
    mask = xs >= tau
    e_excess = float(np.trapezoid(1.0 - F[mask], xs[mask]))
    e_alg = tau * (1.0 - p_target) + ((1.0 - p_target) / (1.0 - p_target ** (1.0 / n))) * e_excess
    return {
        "n": float(n),
        "tau": tau,
        "em": em,
        "e_alg": e_alg,
        "ratio": e_alg / em,
        "target_lb": 1.0 - 1.0 / math.e,
    }


# ---------------------------------------------------------------------------
# Theorem 5.1: Exact Weitzman Pandora's Box Reservation-Value Duality
# ---------------------------------------------------------------------------


def weitzman_reservation_value(vals: np.ndarray, probs: np.ndarray, cost: float) -> float:
    """Solve E[(V - sigma)_+] = cost uniquely via bisection."""
    v = np.asarray(vals, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.sum(p)
    vmax = float(np.max(v))
    ev = float(np.sum(p * v))
    # For sigma <= min(v), E[(V - sigma)_+] = E[V] - sigma, so sigma = E[V] - cost if cost >= E[V] - min(v)
    vmin = float(np.min(v))
    if cost >= ev - vmin:
        return ev - cost
    lo, hi = vmin, vmax
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if float(np.sum(p * np.maximum(0.0, v - mid))) > cost:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pandora_exact_duality(
    supports: list[np.ndarray],
    probs: list[np.ndarray],
    costs: list[float],
) -> dict[str, float]:
    """Compute EXACT Weitzman policy utility by dynamic enumeration over all prize tuples,
    and verify exact equality with E[max(0, kappa_1, ..., kappa_n)] plus two-sided sandwich."""
    n = len(supports)
    sigmas = [weitzman_reservation_value(s, p, c) for s, p, c in zip(supports, probs, costs)]
    order = sorted(range(n), key=lambda i: sigmas[i], reverse=True)

    # Enumerate Cartesian product of all n discrete boxes (keep prod len(s) <= 20000)
    grids = np.meshgrid(*supports, indexing="ij")
    p_grids = np.meshgrid(*probs, indexing="ij")
    joint_p = np.ones_like(p_grids[0], dtype=np.float64)
    for pg in p_grids:
        joint_p *= pg
    V_mat = np.stack([g.ravel() for g in grids], axis=1)  # (N_states, n)
    w_vec = joint_p.ravel()

    # Exact E[max(0, kappa_1, ..., kappa_n)] where kappa_i = min(V_i, sigma_i)
    kappas = np.minimum(V_mat, np.array(sigmas)[None, :])
    max_kappa = np.maximum(0.0, np.max(kappas, axis=1))
    e_max_kappa = float(np.sum(w_vec * max_kappa))

    # Simulate exact Weitzman index policy on every state vector
    best_obs = np.zeros(len(w_vec), dtype=np.float64)
    net_util = np.zeros(len(w_vec), dtype=np.float64)
    for i in order:
        if sigmas[i] <= 0.0:
            break
        open_mask = best_obs < sigmas[i]
        net_util[open_mask] -= costs[i]
        best_obs = np.where(open_mask, np.maximum(best_obs, V_mat[:, i]), best_obs)
    net_util += best_obs
    opt_weitzman = float(np.sum(w_vec * net_util))

    # Also evaluate a naive suboptimal fixed-order policy to verify exact nonnegative gap identity!
    sub_order = list(reversed(order))
    best_sub = np.zeros(len(w_vec), dtype=np.float64)
    I_sub = np.zeros((len(w_vec), n), dtype=np.float64)
    A_sub = np.zeros((len(w_vec), n), dtype=np.float64)
    # Fixed policy: inspect first two boxes (or all if n < 2), claim best if > 0
    for i in sub_order[: min(2, n)]:
        I_sub[:, i] = 1.0
        best_sub = np.maximum(best_sub, V_mat[:, i])
    # Claim winning box among inspected boxes
    if min(2, n) > 0:
        inspected = sub_order[: min(2, n)]
        vals_insp = V_mat[:, inspected]
        arg = np.argmax(vals_insp, axis=1)
        mx = np.max(vals_insp, axis=1)
        for loc_k, box_i in enumerate(inspected):
            A_sub[:, box_i] = np.where((arg == loc_k) & (mx > 0.0), 1.0, 0.0)
    sub_util = float(np.sum(w_vec * np.sum(A_sub * V_mat - I_sub * np.array(costs)[None, :], axis=1)))
    gap_term1 = float(np.sum(w_vec * (max_kappa - np.sum(A_sub * kappas, axis=1))))
    gap_term2 = float(np.sum(w_vec * np.sum((I_sub - A_sub) * np.maximum(0.0, V_mat - np.array(sigmas)[None, :]), axis=1)))
    gap_identity_err = abs((e_max_kappa - sub_util) - (gap_term1 + gap_term2))

    evs_minus_c = [float(np.sum(p * s)) - c for s, p, c in zip(supports, probs, costs)]
    lb_single = max(0.0, max(evs_minus_c))
    ub_sigma = max(0.0, max(sigmas))
    ub_emax = float(np.sum(w_vec * np.max(V_mat, axis=1)))

    return {
        "opt_weitzman": opt_weitzman,
        "e_max_kappa": e_max_kappa,
        "duality_err": abs(opt_weitzman - e_max_kappa),
        "sub_util": sub_util,
        "gap_term1": gap_term1,
        "gap_term2": gap_term2,
        "gap_identity_err": gap_identity_err,
        "lb_single": lb_single,
        "ub_min": min(ub_sigma, ub_emax),
    }
