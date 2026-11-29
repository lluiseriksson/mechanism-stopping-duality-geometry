"""Deterministic pytest suite verifying all four theorems of Track AG."""

from __future__ import annotations

import math
import numpy as np

from src.mechanism_stopping_geometry import (
    bulow_klemperer_discrete_mc_check,
    bulow_klemperer_exponential,
    bulow_klemperer_uniform,
    mhr_monopoly_metrics,
    pandora_exact_duality,
    prophet_exact_discrete,
    prophet_iid_continuous_exact,
)


def test_theorem_2_1_mhr_monopoly_1_over_e_floor() -> None:
    # 1. Exponential(lam): exact equality r* S(r*) = (1/e) E[V]
    for lam in (0.5, 1.0, 2.5):
        res = mhr_monopoly_metrics(
            cdf=lambda x, l=lam: 1.0 - np.exp(-l * x),
            pdf=lambda x, l=lam: l * np.exp(-l * x),
            upper=20.0 / lam,
        )
        assert abs(res["ratio"] - 1.0 / math.e) < 1e-6
        assert res["virtual_err"] < 1e-5

    # 2. Weibull(k >= 1): strictly MHR for k > 1 (ratio strictly > 1/e)
    for k in (1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
        res = mhr_monopoly_metrics(
            cdf=lambda x, kk=k: 1.0 - np.exp(-(x ** kk)),
            pdf=lambda x, kk=k: kk * np.power(np.maximum(x, 1e-15), kk - 1.0) * np.exp(-(x ** kk)),
            upper=15.0 if k <= 1.5 else 6.0,
        )
        assert res["ratio"] >= 1.0 / math.e - 1e-6
        assert res["virtual_err"] < 1e-4

    # 3. Uniform[0, b]: exact r* = b/2, rev = b/4, E[V] = b/2, ratio = 1/2 > 1/e
    for b in (1.0, 3.0, 7.5):
        res = mhr_monopoly_metrics(
            cdf=lambda x, bb=b: np.clip(x / bb, 0.0, 1.0),
            pdf=lambda x, bb=b: np.where(x <= bb, 1.0 / bb, 0.0),
            upper=b,
        )
        assert abs(res["ratio"] - 0.5) < 1e-5
        assert res["ratio"] > 1.0 / math.e

    # 4. Gamma(shape=2, 3, 4) (Erlang, MHR!)
    for shape in (2, 3, 4):
        fact = float(math.factorial(shape - 1))
        def g_pdf(x: np.ndarray, sh: int = shape, ft: float = fact) -> np.ndarray:
            return (x ** (sh - 1)) * np.exp(-x) / ft
        def g_cdf(x: np.ndarray, sh: int = shape) -> np.ndarray:
            s = np.zeros_like(x)
            for j in range(sh):
                s += (x ** j) / math.factorial(j)
            return 1.0 - np.exp(-x) * s
        res = mhr_monopoly_metrics(g_cdf, g_pdf, upper=25.0)
        assert res["ratio"] > 1.0 / math.e
        assert res["virtual_err"] < 1e-4


def test_theorem_3_1_bulow_klemperer_dominance_and_surplus() -> None:
    for n in range(1, 21):
        u = bulow_klemperer_uniform(n)
        assert u["surplus_diff_err"] < 1e-15
        assert u["rev_spa_n1"] > u["rev_mye_n"]
        e = bulow_klemperer_exponential(n, lam=1.0)
        assert e["surplus"] > 0.0

    # Verify pointwise nonnegative surplus decomposition on Unif[a, b] including a > 0!
    for (n, a, b) in [(2, 0.0, 1.0), (4, 0.0, 2.0), (3, 0.5, 2.5), (5, 1.0, 4.0)]:
        mc = bulow_klemperer_discrete_mc_check(n, a, b, samples=60000, seed=20261129 + n)
        assert mc["min_pt_surplus"] >= -1e-14
        assert mc["abs_err"] < 0.015


def test_theorem_4_1_prophet_inequalities() -> None:
    rng = np.random.default_rng(20261130)

    # 1. Exact 2-box sharpness witness approaching 1/2
    for eps in (0.1, 0.02, 0.005):
        s1, p1 = np.array([1.0]), np.array([1.0])
        s2, p2 = np.array([0.0, 1.0 / eps]), np.array([1.0 - eps, eps])
        # Test tau = E[M]/2 = (2 - eps)/2
        r0 = prophet_exact_discrete([s1, s2], [p1, p2], tau=0.5)
        tau_half = 0.5 * r0["em"]
        r = prophet_exact_discrete([s1, s2], [p1, p2], tau=tau_half)
        assert abs(r["em"] - (2.0 - eps)) < 1e-14
        assert r["e_alg"] >= r["sc_lb"] - 1e-14
        assert r["ratio"] >= 0.5 - 1e-14
        assert abs(r["ratio"] - 1.0 / (2.0 - eps)) < 1e-13

    # 2. 30 random independent heterogeneous discrete instances with tau = E[M]/2
    for _ in range(30):
        n = int(rng.integers(3, 8))
        supports, probs = [], []
        for _ in range(n):
            k = int(rng.integers(2, 6))
            s = np.sort(rng.uniform(0.0, 5.0, size=k))
            p = rng.dirichlet(np.ones(k))
            supports.append(s)
            probs.append(p)
        em = prophet_exact_discrete(supports, probs, tau=1.0)["em"]
        r = prophet_exact_discrete(supports, probs, tau=0.5 * em)
        assert r["e_alg"] >= r["sc_lb"] - 1e-13
        assert r["ratio"] >= 0.5 - 1e-13

    # 3. I.I.D. continuous (1 - 1/e) static-threshold prophet inequality
    for n in (2, 3, 5, 10, 25):
        # Uniform[0, 1]
        ru = prophet_iid_continuous_exact(lambda u: u, lambda x: np.clip(x, 0.0, 1.0), 1.0, n)
        assert ru["ratio"] >= 1.0 - 1.0 / math.e - 1e-5
        # Exponential(1)
        re = prophet_iid_continuous_exact(lambda u: -math.log(1.0 - u), lambda x: 1.0 - np.exp(-x), 20.0, n)
        assert re["ratio"] >= 1.0 - 1.0 / math.e - 1e-5
        # Pareto-like bounded power law F(x) = 1 - (1+x)^{-3}
        rp = prophet_iid_continuous_exact(lambda u: (1.0 - u) ** (-1.0 / 3.0) - 1.0, lambda x: 1.0 - (1.0 + x) ** (-3.0), 30.0, n)
        assert rp["ratio"] >= 1.0 - 1.0 / math.e - 1e-4


def test_theorem_5_1_weitzman_pandora_duality() -> None:
    rng = np.random.default_rng(20261131)
    for _ in range(25):
        n = int(rng.integers(3, 6))
        supports, probs, costs = [], [], []
        for _ in range(n):
            s = np.sort(rng.uniform(0.0, 6.0, size=4))
            p = rng.dirichlet(np.ones(4))
            c = float(rng.uniform(0.05, 1.8))
            supports.append(s)
            probs.append(p)
            costs.append(c)
        r = pandora_exact_duality(supports, probs, costs)
        assert r["duality_err"] < 1e-13
        assert r["gap_identity_err"] < 1e-13
        assert r["gap_term1"] >= -1e-14
        assert r["gap_term2"] >= -1e-14
        assert r["sub_util"] <= r["opt_weitzman"] + 1e-13
        assert r["lb_single"] - 1e-13 <= r["opt_weitzman"] <= r["ub_min"] + 1e-13
