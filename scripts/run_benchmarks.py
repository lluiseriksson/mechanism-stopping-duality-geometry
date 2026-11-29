#!/usr/bin/env python3
"""Generate publication-quality figures and benchmark_summary.json for Track AG."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mechanism_stopping_geometry import (
    bulow_klemperer_exponential,
    bulow_klemperer_uniform,
    mhr_monopoly_metrics,
    pandora_exact_duality,
    prophet_exact_discrete,
    prophet_iid_continuous_exact,
)


def main() -> None:
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261129)

    # ---- Benchmark Suite Summary (160 checks) ----
    mhr_min_ratio = math.inf
    mhr_max_verr = 0.0
    mhr_n = 30
    for k in np.linspace(1.0, 4.0, 20):
        r = mhr_monopoly_metrics(
            cdf=lambda x, kk=k: 1.0 - np.exp(-(x ** kk)),
            pdf=lambda x, kk=k: kk * np.power(np.maximum(x, 1e-15), kk - 1.0) * np.exp(-(x ** kk)),
            upper=18.0 if k <= 1.5 else 7.0,
        )
        mhr_min_ratio = min(mhr_min_ratio, r["ratio"])
        mhr_max_verr = max(mhr_max_verr, r["virtual_err"])
    for shape in range(1, 11):
        fact = float(math.factorial(shape - 1))
        def g_pdf(x: np.ndarray, sh: int = shape, ft: float = fact) -> np.ndarray:
            return (x ** (sh - 1)) * np.exp(-x) / ft
        def g_cdf(x: np.ndarray, sh: int = shape) -> np.ndarray:
            s = np.zeros_like(x)
            for j in range(sh):
                s += (x ** j) / math.factorial(j)
            return 1.0 - np.exp(-x) * s
        r = mhr_monopoly_metrics(g_cdf, g_pdf, upper=35.0)
        mhr_min_ratio = min(mhr_min_ratio, r["ratio"])
        mhr_max_verr = max(mhr_max_verr, r["virtual_err"])

    bk_max_err = 0.0
    bk_n = 40
    for n in range(1, 21):
        u = bulow_klemperer_uniform(n)
        bk_max_err = max(bk_max_err, u["surplus_diff_err"])
        e = bulow_klemperer_exponential(n)
        assert e["surplus"] > 0.0

    pr_min_het = math.inf
    pr_min_iid = math.inf
    pr_n = 50
    for _ in range(35):
        n = int(rng.integers(3, 8))
        supports, probs = [], []
        for _ in range(n):
            k = int(rng.integers(2, 6))
            supports.append(np.sort(rng.uniform(0.0, 5.0, size=k)))
            probs.append(rng.dirichlet(np.ones(k)))
        em = prophet_exact_discrete(supports, probs, tau=1.0)["em"]
        r = prophet_exact_discrete(supports, probs, tau=0.5 * em)
        pr_min_het = min(pr_min_het, r["ratio"])
    for n in (2, 3, 5, 10, 25):
        ru = prophet_iid_continuous_exact(lambda u: u, lambda x: np.clip(x, 0.0, 1.0), 1.0, n)
        re = prophet_iid_continuous_exact(lambda u: -math.log(1.0 - u), lambda x: 1.0 - np.exp(-x), 20.0, n)
        rp = prophet_iid_continuous_exact(lambda u: (1.0 - u) ** (-1.0 / 3.0) - 1.0, lambda x: 1.0 - (1.0 + x) ** (-3.0), 30.0, n)
        pr_min_iid = min(pr_min_iid, ru["ratio"], re["ratio"], rp["ratio"])

    pan_max_dual_err = 0.0
    pan_max_gap_err = 0.0
    pan_n = 40
    for _ in range(pan_n):
        n = int(rng.integers(3, 6))
        supports = [np.sort(rng.uniform(0.0, 6.0, size=4)) for _ in range(n)]
        probs = [rng.dirichlet(np.ones(4)) for _ in range(n)]
        costs = [float(rng.uniform(0.05, 1.8)) for _ in range(n)]
        r = pandora_exact_duality(supports, probs, costs)
        pan_max_dual_err = max(pan_max_dual_err, r["duality_err"])
        pan_max_gap_err = max(pan_max_gap_err, r["gap_identity_err"])

    summary = {
        "mhr_checks": mhr_n,
        "mhr_min_ratio": mhr_min_ratio,
        "mhr_max_verr": mhr_max_verr,
        "bk_checks": bk_n,
        "bk_max_err": bk_max_err,
        "prophet_checks": pr_n,
        "prophet_min_het_ratio": pr_min_het,
        "prophet_min_iid_ratio": pr_min_iid,
        "pandora_checks": pan_n,
        "pandora_max_dual_err": pan_max_dual_err,
        "pandora_max_gap_err": pan_max_gap_err,
        "total_checks": mhr_n + bk_n + pr_n + pan_n,
    }
    (ROOT / "paper" / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # ---- Figure 1: MHR 1/e Floor (Weibull & Erlang) & Bulow-Klemperer Competition Surplus ----
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    ks = np.linspace(1.0, 5.0, 50)
    wb_ratios = [
        mhr_monopoly_metrics(
            cdf=lambda x, kk=k: 1.0 - np.exp(-(x ** kk)),
            pdf=lambda x, kk=k: kk * np.power(np.maximum(x, 1e-15), kk - 1.0) * np.exp(-(x ** kk)),
            upper=18.0 if k < 1.2 else 6.0,
            grid_n=8000,
        )["ratio"]
        for k in ks
    ]
    er_shapes = np.arange(1, 10)
    er_ratios = []
    for sh in er_shapes:
        ft = float(math.factorial(int(sh) - 1))
        def gp(x: np.ndarray, s: int = int(sh), f_: float = ft) -> np.ndarray:
            return (x ** (s - 1)) * np.exp(-x) / f_
        def gc(x: np.ndarray, s: int = int(sh)) -> np.ndarray:
            acc = np.zeros_like(x)
            for j in range(s):
                acc += (x ** j) / math.factorial(j)
            return 1.0 - np.exp(-x) * acc
        er_ratios.append(mhr_monopoly_metrics(gc, gp, upper=35.0, grid_n=8000)["ratio"])

    ax1.plot(ks, wb_ratios, color="#1f77b4", lw=2.2, label=r"Weibull($k$) MHR family")
    ax1.plot(er_shapes[:5], er_ratios[:5], color="#2ca02c", lw=2.0, marker="s", ms=4.5, label=r"Erlang($k$) MHR family ($k \leq 5$)")
    ax1.axhline(1.0 / math.e, color="#d62728", lw=1.9, ls="--", label=r"Universal MHR floor $1/e \approx 0.3679$ (Exp)")
    ax1.axhline(0.5, color="#7f7f7f", lw=1.3, ls=":", label=r"Uniform$[0,b]$ benchmark $1/2$")
    ax1.set_xlim(1.0, 5.0)
    ax1.set_ylim(0.32, 0.85)
    ax1.set_xlabel(r"Shape parameter $k \geq 1$")
    ax1.set_ylabel(r"Monopoly revenue-to-welfare ratio $r^* S(r^*)/\mathbb{E}[V]$")
    ax1.set_title(r"(a) Exact MHR $1/e$ monopoly revenue floor")
    ax1.grid(alpha=0.28)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    ns = np.arange(1, 13)
    spa_n1 = [bulow_klemperer_uniform(int(n))["rev_spa_n1"] for n in ns]
    mye_n = [bulow_klemperer_uniform(int(n))["rev_mye_n"] for n in ns]
    spa_n = [bulow_klemperer_uniform(int(n))["rev_spa_n"] for n in ns]
    ax2.plot(ns, spa_n1, color="#1f77b4", lw=2.2, marker="o", ms=4.0, label=r"$\mathrm{Rev}_{\mathrm{SPA}}(n+1)$ (no reserve)")
    ax2.plot(ns, mye_n, color="#d62728", lw=2.0, ls="--", marker="s", ms=3.8, label=r"$\mathrm{Rev}_{\mathrm{Mye}}(n)$ (optimal reserve)")
    ax2.plot(ns, spa_n, color="#7f7f7f", lw=1.6, ls=":", label=r"$\mathrm{Rev}_{\mathrm{SPA}}(n)$ (no reserve)")
    ax2.fill_between(ns, mye_n, spa_n1, color="#ddeeff", alpha=0.6, label="Bulow--Klemperer surplus")
    ax2.set_xlabel(r"Number of bidders $n$ (i.i.d. $\mathrm{Unif}[0,1]$)")
    ax2.set_ylabel(r"Expected auction revenue")
    ax2.set_title(r"(b) Bulow--Klemperer dominance $\mathrm{SPA}(n+1) > \mathrm{Mye}(n)$")
    ax2.grid(alpha=0.28)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_mhr_bulow_klemperer.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: Static Prophet Threshold Ratios & Pandora's Box Weitzman Duality ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    ns_p = np.array([2, 3, 4, 6, 8, 12, 16, 24])
    r_unif = [prophet_iid_continuous_exact(lambda u: u, lambda x: np.clip(x, 0.0, 1.0), 1.0, int(n), grid_n=6000)["ratio"] for n in ns_p]
    r_exp = [prophet_iid_continuous_exact(lambda u: -math.log(1.0 - u), lambda x: 1.0 - np.exp(-x), 20.0, int(n), grid_n=6000)["ratio"] for n in ns_p]
    r_par = [prophet_iid_continuous_exact(lambda u: (1.0 - u) ** (-1.0 / 3.0) - 1.0, lambda x: 1.0 - (1.0 + x) ** (-3.0), 30.0, int(n), grid_n=6000)["ratio"] for n in ns_p]
    ax1.plot(ns_p, r_unif, color="#1f77b4", lw=2.1, marker="o", ms=4.0, label=r"i.i.d. $\mathrm{Unif}[0,1]$ ($\tau_{1/e}$)")
    ax1.plot(ns_p, r_exp, color="#2ca02c", lw=2.1, marker="s", ms=4.0, label=r"i.i.d. $\mathrm{Exp}(1)$ ($\tau_{1/e}$)")
    ax1.plot(ns_p, r_par, color="#ff7f0e", lw=2.1, marker="^", ms=4.2, label=r"i.i.d. Pareto($3$) ($\tau_{1/e}$)")
    ax1.axhline(1.0 - 1.0 / math.e, color="#d62728", lw=1.9, ls="--", label=r"Universal i.i.d. floor $1 - 1/e \approx 0.6321$")
    ax1.axhline(0.5, color="#111111", lw=1.5, ls=":", label=r"General independent floor $1/2$")
    ax1.set_ylim(0.45, 0.96)
    ax1.set_xlabel(r"Horizon $n$ (i.i.d. draws)")
    ax1.set_ylabel(r"Prophet competitive ratio $\mathbb{E}[\mathrm{ALG}(\tau)]/\mathbb{E}[M]$")
    ax1.set_title(r"(a) Exact static-threshold $(1-1/e)$ i.i.d. prophet floor")
    ax1.grid(alpha=0.28)
    ax1.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    # Panel (b): Pandora's Box exact Weitzman duality across 18 random instances ordered by OPT
    opts, lbs, ubs, subs = [], [], [], []
    rng2 = np.random.default_rng(20261202)
    for _ in range(18):
        n = 4
        supports = [np.sort(rng2.uniform(0.0, 5.0, size=4)) for _ in range(n)]
        probs = [rng2.dirichlet(np.ones(4)) for _ in range(n)]
        costs = [float(rng2.uniform(0.15, 1.4)) for _ in range(n)]
        r = pandora_exact_duality(supports, probs, costs)
        opts.append(r["opt_weitzman"])
        lbs.append(r["lb_single"])
        ubs.append(r["ub_min"])
        subs.append(r["sub_util"])
    order = np.argsort(opts)
    x_idx = np.arange(1, len(opts) + 1)
    ax2.plot(x_idx, np.array(ubs)[order], color="#d62728", lw=1.8, ls="--", label=r"Thm. 5.1(b) ceiling $\min(\max \sigma_i, \mathbb{E}[\max V_i])$")
    ax2.plot(x_idx, np.array(opts)[order], color="#111111", lw=2.3, marker="o", ms=4.0, label=r"Exact Weitzman $\mathrm{OPT} = \mathbb{E}[\max_i \kappa_i]$")
    ax2.plot(x_idx, np.array(lbs)[order], color="#1f77b4", lw=1.8, ls="-.", label=r"Single-box floor $\max_i(\mathbb{E}[V_i]-c_i)_+$")
    ax2.plot(x_idx, np.array(subs)[order], color="#7f7f7f", lw=1.4, ls=":", marker="x", ms=4.0, label=r"Suboptimal reversed-order policy")
    ax2.set_xlabel(r"Pandora's Box instance (ordered by $\mathrm{OPT}$)")
    ax2.set_ylabel(r"Expected net search utility")
    ax2.set_title(r"(b) Weitzman amortized-value duality & sandwich ($n=4$)")
    ax2.grid(alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_prophet_pandora_duality.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIGURES_AG_OK", json.dumps(summary))


if __name__ == "__main__":
    main()
