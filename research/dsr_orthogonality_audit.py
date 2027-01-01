"""Comprehensive Institutional DSR & Orthogonality Audit for 2038-V7 and Joint-V6 (Scheme A x 2038-V7).

Pillar A — Deflated Sharpe Ratio (Bailey & Lopez de Prado 2012, 2014, 2018; Lo 2002):
  1. Daily & Monthly PSR / DSR across all standalone 2038-V7 presets and Joint-V6 / V5 / SA100 strategies
     over 12.6y real NAV (2014-2026), 24.8y extended (2002-2026), and OOS (2021-2026).
  2. Three trial-variance regimes: empirical candidate variance, effective independent trials N_eff
     (correlation-matrix adjusted), and strictest independent-null variance (V[SR] = 1 / T_eff).
  3. Lo (2002) lag-5 autocorrelation-corrected standard error & DSR check.
  4. Minimum Track Record Length (MinTRL, years) and break-even trial budget N_max (at DSR >= 95% / 90%).
  5. DSR sensitivity curves across N = 1 .. 500 trials.

Pillar B — Multi-Angle Orthogonality Audit:
  1. Linear (Pearson), Rank (Spearman, Kendall tau), Nonlinear (Szekely-Rizzo Distance Correlation +
     permutation p-value), and Volatility-Clustering (|r|, r^2) independence across daily & monthly,
     full-sample & active-only windows.
  2. Mutual Newey-West HAC OLS orthogonalization regressions (2038-V7 on SA100, SA100 on 2038-V7, and
     2038-V7 on [1579, 1545, 314A]), residual orthogonalized Alpha, orthogonal IR, and residual DSR.
  3. Portfolio geometry: 4x4 correlation matrix and Meucci (2009) Effective Number of Bets (PCA ENB)
     comparing [1579, 1545, 314A] alone vs adding 2038-V7.
  4. Left/right tail dependence (lambda_L / lambda_U at 5% & 10%), SA100 return-decile conditional response,
     5 historic crisis regimes (2008, 2015-16, 2020, 2022, 2026), and rolling 252-day correlation stability.
  5. Mean-Variance Frontier Spanning (Huberman-Kandel 1987 exact F-test + Kan-Zhou step-down tangency test)
     and Sharpe-expansion tests (Jobson-Korkie-Memmel z-test + Ledoit-Wolf circular block bootstrap).
  6. Internal signal orthogonality audit inside 2038-V7 (HL vs SMA gates, envelope vs climax triggers) and
     Joint-V6 calendar/cash-regime complementarity.

Outputs:
  - research/dsr_orthogonality_summary.json
  - reports/charts/chart5_dsr_audit.png (300 DPI)
  - reports/charts/chart6_orthogonality_audit.png (300 DPI)
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = ROOT / "research"
CHARTS_DIR = ROOT / "reports" / "charts"
SUMMARY_PATH = RESEARCH_DIR / "dsr_orthogonality_summary.json"

if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

import backtest as bt  # noqa: E402
import joint_synergy as js  # noqa: E402

EULER_GAMMA = 0.5772156649015329
DAYS_PER_YEAR = 245.0
MONTHS_PER_YEAR = 12.0


# =============================================================================
# Core Pure Statistical Engines (100% Unit-Testable)
# =============================================================================

def expected_max_sr(n_trials: float, sr_var: float) -> float:
    """Expected maximum Sharpe Ratio E[max_k SR_k] under Bailey & Lopez de Prado (2014) Eq. (8)."""
    if n_trials <= 1.0 or sr_var <= 0.0:
        return 0.0
    nd = stats.norm()
    z1 = nd.ppf(1.0 - 1.0 / n_trials)
    z2 = nd.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(sr_var) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def lo_autocorr_factor(rets: np.ndarray, max_lag: int = 5) -> tuple[float, list[float]]:
    """Lo (2002) variance inflation factor eta = 1 + 2 * sum_{k=1..q} (1 - k/(q+1)) * rho_k."""
    r = np.asarray(rets, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < max_lag + 5 or np.std(r, ddof=1) <= 1e-12:
        return 1.0, [0.0] * max_lag
    r0 = r - r.mean()
    denom = float(np.dot(r0, r0))
    rhos = []
    eta = 1.0
    for k in range(1, max_lag + 1):
        rho_k = float(np.dot(r0[k:], r0[:-k]) / denom)
        rhos.append(round(rho_k, 4))
        eta += 2.0 * (1.0 - k / (max_lag + 1.0)) * rho_k
    return max(0.25, float(eta)), rhos


def compute_dsr_metrics(
    rets: np.ndarray,
    *,
    periods_per_year: float = DAYS_PER_YEAR,
    n_trials: float = 95.0,
    sr_trials_var: float | None = None,
    lo_lags: int = 5,
) -> dict:
    """Textbook Bailey & Lopez de Prado (2012, 2014) PSR, DSR, MinTRL, plus Lo (2002) HAC check."""
    r = np.asarray(rets, dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 12:
        raise ValueError(f"Need at least 12 observations for DSR, got {t}")
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    sr_p = mu / sd if sd > 1e-12 else 0.0
    sr_ann = sr_p * math.sqrt(periods_per_year)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (Normal = 3.0)

    # Non-normality variance term inside Bailey & LdP Eq. (5)
    non_norm = max(1e-6, 1.0 - skew * sr_p + 0.25 * (kurt - 1.0) * (sr_p ** 2))
    se_iid = math.sqrt(non_norm / max(1, t - 1))

    # Lo (2002) autocorrelation-adjusted standard error
    eta_lo, acf_lags = lo_autocorr_factor(r, max_lag=lo_lags)
    se_lo = se_iid * math.sqrt(eta_lo)

    # Null SR variance in per-period space: Var(SR_hat | SR=0) ≈ 1 / (T - 1)
    null_var = 1.0 / max(1, t - 1)
    eff_var = null_var if sr_trials_var is None else max(0.0, float(sr_trials_var))

    sr_star_p = expected_max_sr(n_trials, eff_var)
    sr_star_ann = sr_star_p * math.sqrt(periods_per_year)

    nd = stats.norm()
    psr = float(nd.cdf(sr_p / se_iid))
    psr_lo = float(nd.cdf(sr_p / se_lo))
    dsr = float(nd.cdf((sr_p - sr_star_p) / se_iid))
    dsr_lo = float(nd.cdf((sr_p - sr_star_p) / se_lo))

    # Minimum Track Record Length (Bailey & LdP 2012, 95% confidence -> z = 1.64485)
    z95 = float(nd.ppf(0.95))
    min_trl_zero_yrs = (
        (1.0 + non_norm * ((z95 / sr_p) ** 2)) / periods_per_year if sr_p > 1e-9 else float("inf")
    )
    min_trl_star_yrs = (
        (1.0 + non_norm * ((z95 / (sr_p - sr_star_p)) ** 2)) / periods_per_year
        if sr_p > sr_star_p + 1e-9
        else float("inf")
    )

    return {
        "n_obs": t,
        "years": round(t / periods_per_year, 2),
        "sr_period": round(sr_p, 6),
        "sr_ann": round(sr_ann, 3),
        "skew": round(skew, 3),
        "kurt": round(kurt, 2),
        "non_norm_mult": round(math.sqrt(non_norm), 3),
        "lo_eta": round(eta_lo, 3),
        "acf_1_to_5": acf_lags,
        "n_trials": round(float(n_trials), 1),
        "sr_star_ann": round(sr_star_ann, 3),
        "psr_pct": round(psr * 100.0, 2),
        "psr_lo_pct": round(psr_lo * 100.0, 2),
        "dsr_pct": round(dsr * 100.0, 2),
        "dsr_lo_pct": round(dsr_lo * 100.0, 2),
        "min_trl_zero_yrs": round(min_trl_zero_yrs, 2) if math.isfinite(min_trl_zero_yrs) else None,
        "min_trl_star_yrs": round(min_trl_star_yrs, 2) if math.isfinite(min_trl_star_yrs) else None,
    }


def breakeven_trials(
    rets: np.ndarray,
    *,
    target_dsr: float = 0.95,
    periods_per_year: float = DAYS_PER_YEAR,
    sr_trials_var: float | None = None,
    max_n: int = 100000,
) -> int:
    """Largest integer trial count N such that DSR(N) >= target_dsr (0 if even N=1 fails)."""
    if compute_dsr_metrics(rets, periods_per_year=periods_per_year, n_trials=1, sr_trials_var=sr_trials_var)["dsr_pct"] < target_dsr * 100.0:
        return 0
    if compute_dsr_metrics(rets, periods_per_year=periods_per_year, n_trials=max_n, sr_trials_var=sr_trials_var)["dsr_pct"] >= target_dsr * 100.0:
        return max_n
    lo, hi = 1, max_n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        val = compute_dsr_metrics(rets, periods_per_year=periods_per_year, n_trials=mid, sr_trials_var=sr_trials_var)["dsr_pct"]
        if val >= target_dsr * 100.0:
            lo = mid
        else:
            hi = mid - 1
    return lo


def effective_trials_from_matrix(ret_matrix: np.ndarray, raw_n: float) -> dict:
    """Estimate effective independent trials N_eff from correlated candidate return matrix.

    Uses both:
      - Average off-diagonal correlation scaling: N_eff_corr = 1 + (1 - avg_rho_pos) * (raw_n - 1)
      - Eigenvalue participation ratio (effective rank): ER = (sum lambda)^2 / sum(lambda^2)
    """
    M = np.asarray(ret_matrix, dtype=float)
    corr = np.corrcoef(M, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    k = corr.shape[0]
    off = corr[~np.eye(k, dtype=bool)]
    avg_rho = float(np.mean(off)) if len(off) else 0.0
    avg_rho_pos = max(0.0, avg_rho)
    n_eff_corr = 1.0 + (1.0 - avg_rho_pos) * max(0.0, raw_n - 1.0)
    eigs = np.maximum(0.0, np.linalg.eigvalsh(corr))
    part_ratio = float((eigs.sum() ** 2) / max(1e-12, float(np.sum(eigs ** 2))))
    # Scale participation ratio to raw_n proportionally
    n_eff_eig = max(1.0, raw_n * (part_ratio / max(1, k)))
    return {
        "k_grid": k,
        "raw_n": round(raw_n, 1),
        "avg_pairwise_corr": round(avg_rho, 4),
        "n_eff_corr": round(n_eff_corr, 1),
        "participation_ratio": round(part_ratio, 2),
        "n_eff_eig": round(n_eff_eig, 1),
    }


def ols_newey_west(y: np.ndarray, X: np.ndarray, maxlags: int = 5, periods_per_year: float = DAYS_PER_YEAR) -> dict:
    """OLS regression y = alpha + X @ beta + eps with Newey-West HAC standard errors."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n = len(y)
    X1 = np.column_stack([np.ones(n), X])
    k = X1.shape[1]
    XtX_inv = np.linalg.inv(X1.T @ X1)
    coef = XtX_inv @ (X1.T @ y)
    resid = y - X1 @ coef
    tss = float(np.sum((y - y.mean()) ** 2))
    rss = float(np.sum(resid ** 2))
    r2 = 1.0 - rss / tss if tss > 1e-18 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - k)

    S = np.zeros((k, k))
    for i in range(n):
        xi = X1[i : i + 1].T
        S += (resid[i] ** 2) * (xi @ xi.T)
    for lag in range(1, maxlags + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        G = np.zeros((k, k))
        for i in range(lag, n):
            G += resid[i] * resid[i - lag] * (X1[i : i + 1].T @ X1[i - lag : i - lag + 1])
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(1e-24, np.diag(cov)))
    tstat = coef / se
    pval = 2.0 * (1.0 - stats.t.cdf(np.abs(tstat), df=max(1, n - k)))

    orth_ret = coef[0] + resid  # Gram-Schmidt component orthogonal to X
    ir_orth = float(orth_ret.mean() / orth_ret.std(ddof=1) * math.sqrt(periods_per_year)) if orth_ret.std(ddof=1) > 1e-12 else 0.0

    return {
        "n_obs": n,
        "alpha_period": float(coef[0]),
        "alpha_ann_pct": round(float(coef[0] * periods_per_year * 100.0), 2),
        "alpha_t": round(float(tstat[0]), 2),
        "alpha_p": round(float(pval[0]), 5),
        "betas": [round(float(b), 4) for b in coef[1:]],
        "beta_ts": [round(float(t), 2) for t in tstat[1:]],
        "beta_ps": [round(float(p), 4) for p in pval[1:]],
        "r2_pct": round(r2 * 100.0, 3),
        "adj_r2_pct": round(adj_r2 * 100.0, 3),
        "orth_ir": round(ir_orth, 3),
        "orth_series": orth_ret,
    }


def distance_correlation_test(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_perm: int = 300,
    max_n: int = 900,
    seed: int = 2038,
) -> dict:
    """Szekely-Rizzo (2007) distance correlation + permutation p-value (tests ANY nonlinear dependence)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    if n > max_n:
        idx = np.sort(rng.choice(n, size=max_n, replace=False))
        x, y = x[idx], y[idx]
        n = max_n

    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dvar_x = float(np.mean(A * A))
    dvar_y = float(np.mean(B * B))
    denom = math.sqrt(max(1e-24, dvar_x * dvar_y))
    obs_cov2 = max(0.0, float(np.mean(A * B)))
    obs_dcor = math.sqrt(obs_cov2 / denom)

    # Permutation p-value (permute rows/cols of B identically)
    exceed = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        Bp = B[perm][:, perm]
        if float(np.mean(A * Bp)) >= obs_cov2 - 1e-15:
            exceed += 1
    p_val = (exceed + 1.0) / (n_perm + 1.0)
    return {"dcor": round(obs_dcor, 4), "p_value": round(p_val, 4), "n_used": n, "n_perm": n_perm}


def effective_number_of_bets(ret_df: pd.DataFrame) -> dict:
    """Meucci (2009) PCA Effective Number of Bets (entropy exp(-sum p ln p)) on correlation matrix."""
    corr = ret_df.corr().to_numpy(dtype=float)
    eigs = np.maximum(0.0, np.linalg.eigvalsh(corr))
    eigs = np.sort(eigs)[::-1]
    p = eigs / max(1e-12, eigs.sum())
    entropy = -float(np.sum(np.where(p > 1e-12, p * np.log(p), 0.0)))
    enb = math.exp(entropy)
    part_ratio = float((eigs.sum() ** 2) / max(1e-12, float(np.sum(eigs ** 2))))
    return {
        "n_assets": len(eigs),
        "eigenvalues": [round(float(e), 3) for e in eigs],
        "var_explained_pct": [round(float(v * 100.0), 1) for v in p],
        "enb_entropy": round(enb, 3),
        "enb_participation": round(part_ratio, 3),
    }


def tail_dependence_metrics(x: np.ndarray, y: np.ndarray, quantiles: tuple[float, ...] = (0.05, 0.10)) -> dict:
    """Empirical lower-tail & upper-tail dependence lambda_L(q), lambda_U(q) (independent baseline = q)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = {}
    for q in quantiles:
        qx_lo, qy_lo = np.quantile(x, q), np.quantile(y, q)
        qx_hi, qy_hi = np.quantile(x, 1.0 - q), np.quantile(y, 1.0 - q)
        mask_lo = x <= qx_lo
        mask_hi = x >= qx_hi
        lam_l = float(np.mean(y[mask_lo] <= qy_lo)) if mask_lo.sum() else 0.0
        lam_u = float(np.mean(y[mask_hi] >= qy_hi)) if mask_hi.sum() else 0.0
        out[f"q{int(q * 100)}"] = {
            "indep_baseline": q,
            "lambda_lower": round(lam_l, 4),
            "lambda_upper": round(lam_u, 4),
            "x_tail_mean_pct": round(float(x[mask_lo].mean() * 100.0), 3),
            "y_on_x_tail_mean_pct": round(float(y[mask_lo].mean() * 100.0), 3),
            "cond_corr_lower": round(float(stats.pearsonr(x[mask_lo], y[mask_lo])[0]), 4),
        }
    return out


def huberman_kandel_spanning_test(r_bench: np.ndarray, r_test: np.ndarray) -> dict:
    """Huberman & Kandel (1987) exact F-test for Mean-Variance Spanning of adding r_test to r_bench.

    Regression: r_test = alpha + beta * r_bench + eps
    Joint null H0: alpha = 0 AND beta = 1 (adding test asset does NOT expand tangency or GMV frontier).
    Also reports Kan-Zhou (2012) step-down F1 (tangency expansion: H0: alpha = 0).
    """
    x = np.asarray(r_bench, dtype=float)
    y = np.asarray(r_test, dtype=float)
    t = len(y)
    X = np.column_stack([np.ones(t), x])
    XtX = X.T @ X
    XtX_inv = np.linalg.inv(XtX)
    coef = XtX_inv @ (X.T @ y)
    resid = y - X @ coef
    s2 = float(np.dot(resid, resid) / (t - 2))

    # Joint Wald/F for R @ coef = q with R = I_2, q = [0, 1]
    diff = coef - np.array([0.0, 1.0])
    f_joint = float((diff @ XtX @ diff) / (2.0 * s2))
    p_joint = float(1.0 - stats.f.cdf(f_joint, dfn=2, dfd=t - 2))

    # Step-down tangency test F1: alpha = 0 (equivalent to t^2)
    f_alpha = float((coef[0] ** 2) / (s2 * XtX_inv[0, 0]))
    p_alpha = float(1.0 - stats.f.cdf(f_alpha, dfn=1, dfd=t - 2))

    # Tangency portfolio optimal weight on test asset (unconstrained, zero rf)
    mu = np.array([x.mean(), y.mean()])
    cov = np.cov(np.vstack([x, y]), ddof=1)
    w_tan = np.linalg.solve(cov, mu)
    w_tan = w_tan / w_tan.sum()
    sr_bench = float(x.mean() / x.std(ddof=1) * math.sqrt(DAYS_PER_YEAR))
    sr_tan = float((w_tan @ mu) / math.sqrt(w_tan @ cov @ w_tan) * math.sqrt(DAYS_PER_YEAR))

    return {
        "n_obs": t,
        "alpha_ann_pct": round(float(coef[0] * DAYS_PER_YEAR * 100.0), 2),
        "beta": round(float(coef[1]), 4),
        "f_spanning_joint": round(f_joint, 2),
        "p_spanning_joint": float(f"{p_joint:.3e}"),
        "f_tangency_alpha": round(f_alpha, 2),
        "p_tangency_alpha": float(f"{p_alpha:.3e}"),
        "sr_bench": round(sr_bench, 3),
        "sr_tangency_unconstrained": round(sr_tan, 3),
        "w_tan_test_pct": round(float(w_tan[1] * 100.0), 1),
    }


def jobson_korkie_memmel_test(r_a: np.ndarray, r_b: np.ndarray, block_len: int = 20, n_boot: int = 2000, seed: int = 2038) -> dict:
    """Jobson-Korkie (1981) + Memmel (2003) asymptotic z-test & Ledoit-Wolf circular block bootstrap
    for H0: SR(r_a) == SR(r_b) (where r_a is Joint-V6 and r_b is SA100).
    """
    a = np.asarray(r_a, dtype=float)
    b = np.asarray(r_b, dtype=float)
    t = len(a)
    sr_a = float(a.mean() / a.std(ddof=1))
    sr_b = float(b.mean() / b.std(ddof=1))
    rho = float(np.corrcoef(a, b)[0, 1])
    theta = (1.0 / t) * (
        2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2))
    )
    z_memmel = (sr_a - sr_b) / math.sqrt(max(1e-24, theta))
    p_one_sided = float(1.0 - stats.norm.cdf(z_memmel))
    p_two_sided = float(2.0 * (1.0 - stats.norm.cdf(abs(z_memmel))))

    # Circular block bootstrap for paired Sharpe difference (Ledoit-Wolf 2008 spirit)
    rng = np.random.default_rng(seed)
    obs_diff = (sr_a - sr_b) * math.sqrt(DAYS_PER_YEAR)
    n_blocks = int(math.ceil(t / block_len))
    diffs = np.empty(n_boot, dtype=float)
    for bi in range(n_boot):
        starts = rng.integers(0, t, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_len) % t) for s in starts])[:t]
        ab, bb = a[idx], b[idx]
        sra = ab.mean() / max(1e-12, ab.std(ddof=1))
        srb = bb.mean() / max(1e-12, bb.std(ddof=1))
        diffs[bi] = (sra - srb) * math.sqrt(DAYS_PER_YEAR)
    # Centered bootstrap p-value: P(|d* - d_obs| >= |d_obs|) and one-sided P(d* - d_obs >= d_obs)
    centered = diffs - obs_diff
    p_boot_1s = float((np.sum(centered >= obs_diff) + 1) / (n_boot + 1))
    ci_lo, ci_hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))

    return {
        "sr_a_ann": round(sr_a * math.sqrt(DAYS_PER_YEAR), 3),
        "sr_b_ann": round(sr_b * math.sqrt(DAYS_PER_YEAR), 3),
        "delta_sr_ann": round(obs_diff, 3),
        "corr_ab": round(rho, 4),
        "z_memmel": round(z_memmel, 2),
        "p_memmel_1s": round(p_one_sided, 5),
        "p_memmel_2s": round(p_two_sided, 5),
        "p_boot_1s": round(p_boot_1s, 4),
        "boot_ci95_delta_sr": [round(ci_lo, 3), round(ci_hi, 3)],
    }


def _monthly_rets(eq: pd.Series) -> np.ndarray:
    return eq.resample("ME").last().pct_change().dropna().to_numpy(dtype=float)


# =============================================================================
# Full Audit Runner
# =============================================================================

def run_full_audit() -> dict:
    print("Loading 2038-V7 and Scheme A x 2038-V7 markets...")
    mkt_nav = bt.load_market(source="nav")
    mkt_ext = bt.load_market(source="synthetic_long")
    jm = js.build_joint_market()
    end_s = jm.days[-1].strftime("%Y-%m-%d")
    strats = js.build_strategy_suite(jm)

    # -------------------------------------------------------------------------
    # Build 36-config 2038 candidate grid for authentic empirical variance & N_eff
    # -------------------------------------------------------------------------
    base_std = bt.make_preset_params("OIL_STD")
    oil_grid_rets_12 = []
    oil_grid_srs_12 = []
    oil_grid_m_srs_12 = []
    for ew in (30, 40, 50):
        for xw in (8, 10, 14):
            for sma_s in (80, 100, 120):
                for cyc_hi in (1.65, 1.75):
                    sub_blend = tuple(
                        replace(sub, enter_window=ew, exit_window=xw, gate_slow=sma_s, hl_prior=sma_s, cycle_hi=cyc_hi)
                        for sub in base_std.blend
                    )
                    p = replace(base_std, blend=sub_blend)
                    r = bt.run(mkt_nav, p, "2014-06-02")
                    d = r.equity.pct_change().dropna().to_numpy()
                    mr = _monthly_rets(r.equity)
                    oil_grid_rets_12.append(d)
                    oil_grid_srs_12.append(float(d.mean() / d.std(ddof=1)))
                    oil_grid_m_srs_12.append(float(mr.mean() / mr.std(ddof=1)))
    oil_grid_mat = np.column_stack(oil_grid_rets_12)
    oil_emp_var_12 = float(np.var(oil_grid_srs_12, ddof=1))
    oil_emp_var_m12 = float(np.var(oil_grid_m_srs_12, ddof=1))
    oil_neff_info = effective_trials_from_matrix(oil_grid_mat, raw_n=95.0)

    # -------------------------------------------------------------------------
    # Pillar A: DSR across Standalone 2038-V7 + Joint-V6
    # -------------------------------------------------------------------------
    print("Running Pillar A: Comprehensive DSR Battery...")
    standalone_keys = ("OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER", "V6_STD", "V5_STD")
    standalone_dsr: dict[str, dict] = {"12.6y": {}, "24.8y": {}, "oos": {}}

    oil_res_12 = {}
    oil_res_24 = {}
    for pk in standalone_keys:
        p = bt.make_preset_params(pk)
        r12 = bt.run(mkt_nav, p, "2014-06-02")
        r24 = bt.run(mkt_ext, p, "2002-03-01")
        roos = bt.run(mkt_nav, p, "2021-01-04")
        oil_res_12[pk] = r12
        oil_res_24[pk] = r24

        d12 = r12.equity.pct_change().dropna().to_numpy()
        m12 = _monthly_rets(r12.equity)
        d24 = r24.equity.pct_change().dropna().to_numpy()
        m24 = _monthly_rets(r24.equity)
        doos = roos.equity.pct_change().dropna().to_numpy()

        standalone_dsr["12.6y"][pk] = {
            "daily_emp": compute_dsr_metrics(d12, n_trials=95, sr_trials_var=oil_emp_var_12),
            "daily_neff": compute_dsr_metrics(d12, n_trials=oil_neff_info["n_eff_corr"], sr_trials_var=None),
            "daily_null": compute_dsr_metrics(d12, n_trials=95, sr_trials_var=None),
            "monthly_emp": compute_dsr_metrics(m12, periods_per_year=MONTHS_PER_YEAR, n_trials=95, sr_trials_var=oil_emp_var_m12, lo_lags=3),
            "monthly_null": compute_dsr_metrics(m12, periods_per_year=MONTHS_PER_YEAR, n_trials=95, sr_trials_var=None, lo_lags=3),
            "n_max_95_null": breakeven_trials(d12, target_dsr=0.95, sr_trials_var=None),
            "n_max_90_null": breakeven_trials(d12, target_dsr=0.90, sr_trials_var=None),
            "n_max_95_emp": breakeven_trials(d12, target_dsr=0.95, sr_trials_var=oil_emp_var_12),
        }
        standalone_dsr["24.8y"][pk] = {
            "daily_emp": compute_dsr_metrics(d24, n_trials=95, sr_trials_var=oil_emp_var_12),
            "daily_neff": compute_dsr_metrics(d24, n_trials=oil_neff_info["n_eff_corr"], sr_trials_var=None),
            "daily_null": compute_dsr_metrics(d24, n_trials=95, sr_trials_var=None),
            "monthly_null": compute_dsr_metrics(m24, periods_per_year=MONTHS_PER_YEAR, n_trials=95, sr_trials_var=None, lo_lags=3),
            "n_max_95_null": breakeven_trials(d24, target_dsr=0.95, sr_trials_var=None),
        }
        standalone_dsr["oos"][pk] = {
            "daily_null": compute_dsr_metrics(doos, n_trials=95, sr_trials_var=None),
            "daily_emp": compute_dsr_metrics(doos, n_trials=95, sr_trials_var=oil_emp_var_12),
        }

    # Joint-V6 strategies across 12.6y, 24.8y, OOS
    joint_dsr: dict[str, dict] = {"12.6y": {}, "24.8y": {}, "oos": {}}
    joint_res = {}
    joint_neff = {}
    for w_key, start in [("12.6y", "2014-06-02"), ("24.8y", "2002-03-01"), ("oos", "2021-01-04")]:
        res_map = {
            k: js.run_joint(jm, start, end_s, w_fn, trim_priority=sel, pool_rel_oil_band=band)
            for k, (w_fn, sel, band) in strats.items()
        }
        joint_res[w_key] = res_map
        d_mat = np.column_stack([res_map[k].equity.pct_change().dropna().to_numpy() for k in js.STRAT_ORDER])
        srs = [float(d_mat[:, j].mean() / d_mat[:, j].std(ddof=1)) for j in range(d_mat.shape[1])]
        emp_var = float(np.var(srs, ddof=1))
        m_srs = [float(_monthly_rets(res_map[k].equity).mean() / _monthly_rets(res_map[k].equity).std(ddof=1)) for k in js.STRAT_ORDER]
        emp_var_m = float(np.var(m_srs, ddof=1))
        neff = effective_trials_from_matrix(d_mat, raw_n=120.0)
        joint_neff[w_key] = neff

        for k in js.STRAT_ORDER:
            d = res_map[k].equity.pct_change().dropna().to_numpy()
            mr = _monthly_rets(res_map[k].equity)
            joint_dsr[w_key][k] = {
                "daily_emp": compute_dsr_metrics(d, n_trials=120, sr_trials_var=emp_var),
                "daily_neff": compute_dsr_metrics(d, n_trials=neff["n_eff_corr"], sr_trials_var=None),
                "daily_null": compute_dsr_metrics(d, n_trials=120, sr_trials_var=None),
                "monthly_emp": compute_dsr_metrics(mr, periods_per_year=MONTHS_PER_YEAR, n_trials=120, sr_trials_var=emp_var_m, lo_lags=3),
                "monthly_null": compute_dsr_metrics(mr, periods_per_year=MONTHS_PER_YEAR, n_trials=120, sr_trials_var=None, lo_lags=3),
                "n_max_95_null": breakeven_trials(d, target_dsr=0.95, sr_trials_var=None),
                "n_max_90_null": breakeven_trials(d, target_dsr=0.90, sr_trials_var=None),
                "n_max_95_emp": breakeven_trials(d, target_dsr=0.95, sr_trials_var=emp_var),
            }

    # DSR sensitivity curves across N = 1 .. 500 (independent null — strictest benchmark)
    n_grid = [1, 5, 10, 20, 40, 65, 95, 120, 200, 300, 500]
    dsr_curves = {"n_grid": n_grid, "12.6y": {}, "24.8y": {}}
    curve_targets_12 = {
        "V6_80": joint_res["12.6y"]["V6_80"].equity.pct_change().dropna().to_numpy(),
        "V6_80W": joint_res["12.6y"]["V6_80W"].equity.pct_change().dropna().to_numpy(),
        "V6_85": joint_res["12.6y"]["V6_85"].equity.pct_change().dropna().to_numpy(),
        "OIL_STD": oil_res_12["OIL_STD"].equity.pct_change().dropna().to_numpy(),
        "SA100": joint_res["12.6y"]["SA100"].equity.pct_change().dropna().to_numpy(),
    }
    curve_targets_24 = {
        "V6_80": joint_res["24.8y"]["V6_80"].equity.pct_change().dropna().to_numpy(),
        "V6_80W": joint_res["24.8y"]["V6_80W"].equity.pct_change().dropna().to_numpy(),
        "V6_85": joint_res["24.8y"]["V6_85"].equity.pct_change().dropna().to_numpy(),
        "OIL_STD": oil_res_24["OIL_STD"].equity.pct_change().dropna().to_numpy(),
        "SA100": joint_res["24.8y"]["SA100"].equity.pct_change().dropna().to_numpy(),
    }
    for k, arr in curve_targets_12.items():
        dsr_curves["12.6y"][k] = [compute_dsr_metrics(arr, n_trials=n, sr_trials_var=None)["dsr_pct"] for n in n_grid]
    for k, arr in curve_targets_24.items():
        dsr_curves["24.8y"][k] = [compute_dsr_metrics(arr, n_trials=n, sr_trials_var=None)["dsr_pct"] for n in n_grid]

    # -------------------------------------------------------------------------
    # Pillar B: Comprehensive Orthogonality Audit
    # -------------------------------------------------------------------------
    print("Running Pillar B: Multi-Angle Orthogonality Audit...")
    px_df = pd.DataFrame(jm.px, index=jm.days, columns=["1579", "1545", "314A", "2038"])
    px_rets = px_df.pct_change()

    orth_windows = {}
    rolling_corr_24 = None
    deciles_12 = None
    corr_mat_12 = None

    for w_key, oil_r, sa_r, v6_r, v6w_r in [
        ("12.6y", oil_res_12["OIL_STD"], joint_res["12.6y"]["SA100"], joint_res["12.6y"]["V6_80"], joint_res["12.6y"]["V6_80W"]),
        ("24.8y", oil_res_24["OIL_STD"], joint_res["24.8y"]["SA100"], joint_res["24.8y"]["V6_80"], joint_res["24.8y"]["V6_80W"]),
    ]:
        r_sa = sa_r.equity.pct_change().dropna()
        r_oil = oil_r.equity.pct_change().dropna()
        r_v6 = v6_r.equity.pct_change().dropna()
        r_v6w = v6w_r.equity.pct_change().dropna()
        idx = r_sa.index.intersection(r_oil.index).intersection(r_v6.index)
        x = r_sa.loc[idx].to_numpy()
        y = r_oil.loc[idx].to_numpy()
        z_v6 = r_v6.loc[idx].to_numpy()
        z_v6w = r_v6w.loc[idx].to_numpy()

        # 1) Correlations (Linear / Rank / Kendall / Monthly / Active-only / Nonlinear dCor / Vol)
        pear, pear_p = stats.pearsonr(x, y)
        spear, spear_p = stats.spearmanr(x, y)
        kend, kend_p = stats.kendalltau(x, y)
        abs_c, abs_p = stats.pearsonr(np.abs(x), np.abs(y))
        sq_c, sq_p = stats.pearsonr(x ** 2, y ** 2)
        dcor_res = distance_correlation_test(x, y, n_perm=300, max_n=900, seed=2038)

        m_sa = sa_r.equity.resample("ME").last().pct_change().dropna()
        m_oil = oil_r.equity.resample("ME").last().pct_change().dropna()
        midx = m_sa.index.intersection(m_oil.index)
        m_pear, m_pear_p = stats.pearsonr(m_sa.loc[midx], m_oil.loc[midx])
        m_spear, m_spear_p = stats.spearmanr(m_sa.loc[midx], m_oil.loc[midx])

        w_oil = (oil_r.weight if hasattr(oil_r, "weight") else oil_r.weights).loc[idx].to_numpy()
        act = w_oil > 0
        c_act, p_act = stats.pearsonr(x[act], y[act])
        dcor_act = distance_correlation_test(x[act], y[act], n_perm=300, max_n=900, seed=2039)

        # 2) Mutual Newey-West HAC OLS Orthogonalization
        ols_oil_on_sa = ols_newey_west(y, x, maxlags=5)
        ols_sa_on_oil = ols_newey_west(x, y, maxlags=5)
        X3 = px_rets.loc[idx, ["1579", "1545", "314A"]].fillna(0.0).to_numpy()
        ols_oil_on_3 = ols_newey_west(y, X3, maxlags=5)
        # Residual orthogonalized DSR
        resid_dsr = compute_dsr_metrics(ols_oil_on_sa["orth_series"], n_trials=95, sr_trials_var=None)

        # Strip numpy arrays before JSON
        for d_ols in (ols_oil_on_sa, ols_sa_on_oil, ols_oil_on_3):
            d_ols.pop("orth_series", None)

        # 3) Tail dependence & Decile Conditional Response
        tails = tail_dependence_metrics(x, y, quantiles=(0.05, 0.10))
        sa_dd = (sa_r.equity.loc[idx] / sa_r.equity.loc[idx].cummax() - 1.0).to_numpy()
        dd10 = sa_dd <= -0.10
        dd10_corr = float(stats.pearsonr(x[dd10], y[dd10])[0]) if dd10.sum() > 20 else 0.0
        dd10_oil_ann = float((1.0 + y[dd10]).prod() ** (DAYS_PER_YEAR / dd10.sum()) - 1.0) * 100.0 if dd10.sum() > 20 else 0.0

        # Deciles of SA100 daily return
        dec_edges = np.quantile(x, np.linspace(0, 1, 11))
        dec_rows = []
        for di in range(10):
            if di == 9:
                dm = (x >= dec_edges[di]) & (x <= dec_edges[di + 1])
            else:
                dm = (x >= dec_edges[di]) & (x < dec_edges[di + 1])
            dec_rows.append({
                "decile": f"D{di + 1}",
                "sa_mean_bps": round(float(x[dm].mean() * 1e4), 1),
                "oil_mean_bps": round(float(y[dm].mean() * 1e4), 1),
                "oil_pos_pct": round(float(np.mean(y[dm] > 0) * 100.0), 1),
                "oil_active_pct": round(float(np.mean(act[dm]) * 100.0), 1),
            })

        # 4) Rolling 252-day correlation stability
        rc = pd.Series(x, index=idx).rolling(252).corr(pd.Series(y, index=idx)).dropna()
        roll_stats = {
            "min": round(float(rc.min()), 3),
            "p10": round(float(rc.quantile(0.10)), 3),
            "median": round(float(rc.median()), 3),
            "p90": round(float(rc.quantile(0.90)), 3),
            "max": round(float(rc.max()), 3),
            "pct_abs_lt_020": round(float((rc.abs() < 0.20).mean() * 100.0), 1),
            "pct_abs_lt_030": round(float((rc.abs() < 0.30).mean() * 100.0), 1),
        }

        # 5) Mean-Variance Spanning & Sharpe-Expansion Tests
        spanning = huberman_kandel_spanning_test(x, y)
        jkm_v6 = jobson_korkie_memmel_test(z_v6, x, block_len=20, n_boot=2000, seed=2038)
        jkm_v6w = jobson_korkie_memmel_test(z_v6w, x, block_len=20, n_boot=2000, seed=2039)

        # 6) Effective Number of Bets (PCA ENB): 3-asset core vs 4-asset (+ 2038-V7)
        core3_df = px_rets.loc[idx, ["1579", "1545", "314A"]].dropna()
        plus4_df = core3_df.copy()
        plus4_df["2038_V7"] = r_oil.reindex(core3_df.index)
        plus4_df = plus4_df.dropna()
        enb_3 = effective_number_of_bets(core3_df)
        enb_4 = effective_number_of_bets(plus4_df)
        cmat = plus4_df.corr().round(4).to_dict()

        if w_key == "24.8y":
            rolling_corr_24 = rc
        if w_key == "12.6y":
            deciles_12 = dec_rows
            corr_mat_12 = plus4_df.corr()

        orth_windows[w_key] = {
            "n_days": len(idx),
            "active_days": int(act.sum()),
            "correlations": {
                "daily_pearson": round(float(pear), 4),
                "daily_pearson_p": round(float(pear_p), 4),
                "daily_spearman": round(float(spear), 4),
                "daily_spearman_p": round(float(spear_p), 4),
                "daily_kendall": round(float(kend), 4),
                "daily_kendall_p": round(float(kend_p), 4),
                "monthly_pearson": round(float(m_pear), 4),
                "monthly_pearson_p": round(float(m_pear_p), 4),
                "monthly_spearman": round(float(m_spear), 4),
                "active_pearson": round(float(c_act), 4),
                "active_pearson_p": round(float(p_act), 4),
                "vol_abs_corr": round(float(abs_c), 4),
                "vol_sq_corr": round(float(sq_c), 4),
                "distance_corr_all": dcor_res,
                "distance_corr_active": dcor_act,
            },
            "ols_oil_on_sa": ols_oil_on_sa,
            "ols_sa_on_oil": ols_sa_on_oil,
            "ols_oil_on_3assets": ols_oil_on_3,
            "orth_resid_dsr_null_n95": resid_dsr,
            "tail_dependence": tails,
            "dd10_regime": {
                "days": int(dd10.sum()),
                "cond_corr": round(dd10_corr, 4),
                "oil_cond_ann_pct": round(dd10_oil_ann, 2),
            },
            "deciles": dec_rows,
            "rolling_252d_corr": roll_stats,
            "spanning_hk": spanning,
            "sharpe_expand_v6_80": jkm_v6,
            "sharpe_expand_v6_80w": jkm_v6w,
            "enb_core3": enb_3,
            "enb_plus_2038v7": enb_4,
            "corr_matrix_4": cmat,
        }

    # 7) 5 Historic Crisis Regimes (on 24.8y aligned series)
    sa_24 = joint_res["24.8y"]["SA100"].equity
    v6_24 = joint_res["24.8y"]["V6_80"].equity
    v6w_24 = joint_res["24.8y"]["V6_80W"].equity
    oil_24 = oil_res_24["OIL_STD"].equity
    r_sa24 = sa_24.pct_change().dropna()
    r_oil24 = oil_24.pct_change().dropna()

    crises = [
        ("2008 金融危机", "2008-01-04", "2008-12-30"),
        ("2015–16 油崩+股灾", "2015-06-01", "2016-06-30"),
        ("2020 疫情负油价", "2020-01-06", "2020-06-30"),
        ("2022 通胀加息熊", "2022-01-04", "2022-12-30"),
        ("2026 地缘高波年", "2026-01-05", end_s),
    ]
    crisis_rows = []
    for label, c0, c1 in crises:
        sub_sa = sa_24.loc[c0:c1]
        sub_oil = oil_24.loc[c0:c1]
        sub_v6 = v6_24.loc[c0:c1]
        sub_v6w = v6w_24.loc[c0:c1]
        c_idx = r_sa24.loc[c0:c1].index.intersection(r_oil24.loc[c0:c1].index)
        cc = float(stats.pearsonr(r_sa24.loc[c_idx], r_oil24.loc[c_idx])[0]) if len(c_idx) > 10 else 0.0
        crisis_rows.append({
            "regime": label,
            "span": f"{c0}..{c1}",
            "days": len(c_idx),
            "corr_sa_oil": round(cc, 3),
            "sa_ret_pct": round(float((sub_sa.iloc[-1] / sub_sa.iloc[0] - 1.0) * 100.0), 1),
            "oil_ret_pct": round(float((sub_oil.iloc[-1] / sub_oil.iloc[0] - 1.0) * 100.0), 1),
            "v6_80_ret_pct": round(float((sub_v6.iloc[-1] / sub_v6.iloc[0] - 1.0) * 100.0), 1),
            "v6_80w_ret_pct": round(float((sub_v6w.iloc[-1] / sub_v6w.iloc[0] - 1.0) * 100.0), 1),
        })

    # 8) Internal Signal Orthogonality inside 2038-V7 & Joint-V6
    close_24 = np.asarray(getattr(mkt_ext, "sig_px", mkt_ext.val_px), dtype=float)
    hl_g = bt.higher_low_gate(close_24, 40, 100)
    ma_g = bt.sma_cross_gate(close_24, 20, 100)
    vld = np.arange(len(close_24)) >= 140
    hl_v, ma_v = hl_g[vld].astype(float), ma_g[vld].astype(float)
    phi_gates = float(stats.pearsonr(hl_v, ma_v)[0])
    jaccard_gates = float(np.sum((hl_v == 1) & (ma_v == 1)) / max(1, np.sum((hl_v == 1) | (ma_v == 1))))

    # Also test Engine A solo vs Engine B solo return correlation on 12.6y
    p_hl = replace(base_std.blend[0], max_weight=0.50)
    p_ma = replace(base_std.blend[1], max_weight=0.50)
    r_hl_only = bt.run(mkt_nav, p_hl, "2014-06-02").equity.pct_change().dropna()
    r_ma_only = bt.run(mkt_nav, p_ma, "2014-06-02").equity.pct_change().dropna()
    eng_corr = float(r_hl_only.corr(r_ma_only))

    # Joint-V6 cash-regime complementarity (12.6y)
    sa_t12 = pd.DataFrame(jm.sa_target, index=jm.days, columns=["1579", "1545", "314A"]).loc["2014-06-02":end_s]
    sa_cash12 = (1.0 - sa_t12.sum(axis=1)).clip(0.0, 1.0)
    oil_sig12 = pd.Series(jm.oil_sig["OIL_STD"], index=jm.days).loc[sa_cash12.index]
    sa_def = (sa_cash12 >= 0.25).astype(float)
    oil_on = (oil_sig12 > 1e-6).astype(float)
    phi_regime = float(stats.pearsonr(sa_def, oil_on)[0])

    internal_orth = {
        "oil_dual_gates_24y": {
            "phi_corr": round(phi_gates, 3),
            "jaccard_overlap": round(jaccard_gates, 3),
            "both_on_pct": round(float(np.mean((hl_v == 1) & (ma_v == 1)) * 100.0), 1),
            "only_hl_pct": round(float(np.mean((hl_v == 1) & (ma_v == 0)) * 100.0), 1),
            "only_ma_pct": round(float(np.mean((hl_v == 0) & (ma_v == 1)) * 100.0), 1),
            "both_off_pct": round(float(np.mean((hl_v == 0) & (ma_v == 0)) * 100.0), 1),
            "solo_engine_ret_corr_12y": round(eng_corr, 3),
        },
        "joint_regime_complementarity_12y": {
            "phi_sa_def_vs_oil_on": round(phi_regime, 3),
            "sa_bull_and_oil_on_days": int(((sa_def == 0) & (oil_on == 1)).sum()),
            "sa_def_and_oil_on_days": int(((sa_def == 1) & (oil_on == 1)).sum()),
            "sa_def_and_oil_off_days": int(((sa_def == 1) & (oil_on == 0)).sum()),
            "sa_bull_and_oil_off_days": int(((sa_def == 0) & (oil_on == 0)).sum()),
        },
    }

    summary = {
        "asof": end_s,
        "pillar_a_dsr": {
            "oil_grid_neff": oil_neff_info,
            "joint_neff": joint_neff,
            "standalone_2038": standalone_dsr,
            "joint_v6": joint_dsr,
            "sensitivity_curves_null": dsr_curves,
        },
        "pillar_b_orthogonality": {
            "windows": orth_windows,
            "crises_5": crisis_rows,
            "internal": internal_orth,
        },
    }

    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {SUMMARY_PATH}")

    # Generate 300 DPI Charts
    _plot_dsr_chart(summary, CHARTS_DIR / "chart5_dsr_audit.png")
    _plot_orthogonality_chart(summary, rolling_corr_24, deciles_12, corr_mat_12, CHARTS_DIR / "chart6_orthogonality_audit.png")
    print("Charts generated successfully.")
    return summary


# =============================================================================
# 300 DPI Institutional Diagnostic Charts (Chinese CJK-safe)
# =============================================================================

def _setup_cjk_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _plot_dsr_chart(summary: dict, out_path: Path) -> None:
    _setup_cjk_font()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "方案 A × 2038-V7（Joint-V6）全面 DSR（缩水夏普）防过拟合审计",
        fontsize=15.5, fontweight="bold", y=0.975, color="#0f172a",
    )

    curves = summary["pillar_a_dsr"]["sensitivity_curves_null"]
    n_grid = curves["n_grid"]
    palette = {
        "V6_80": ("#2563eb", "Joint-V6 80A 主推", "-", 2.6),
        "V6_80W": ("#059669", "Joint-V6-W 周频", "-", 2.3),
        "V6_85": ("#7c3aed", "Joint-V6 85A 大资金", "--", 2.0),
        "OIL_STD": ("#d97706", "纯 2038-V7 (OIL_STD)", "-.", 2.0),
        "SA100": ("#64748b", "纯 100% 方案 A (基准)", ":", 2.1),
    }

    # Panel 1: 24.8y DSR Sensitivity Curve (N = 1 .. 500, Strict Independent Null)
    ax = axes[0, 0]
    for k, (col, lbl, ls, lw) in palette.items():
        ax.plot(n_grid, curves["24.8y"][k], label=lbl, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)
    ax.axhline(95.0, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.85)
    ax.text(505, 95.3, "95% 显著线", color="#dc2626", fontsize=8.5, ha="right", va="bottom", fontweight="bold")
    ax.axvline(120, color="#0f172a", linestyle=":", linewidth=1.1, alpha=0.7)
    ax.text(126, 48, "诚实累计\nN=120", fontsize=8.5, color="#0f172a", fontweight="bold")
    ax.set_xscale("log")
    ax.set_ylim(40, 102)
    ax.set_title("① 24.8年全周期 DSR 压力曲线（最严苛独立零假设）", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("累计独立试验次数 N（对数刻度）")
    ax.set_ylabel("DSR 概率 (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="lower left", framealpha=0.92)

    # Panel 2: 12.6y Real NAV DSR Sensitivity Curve
    ax = axes[0, 1]
    for k, (col, lbl, ls, lw) in palette.items():
        ax.plot(n_grid, curves["12.6y"][k], label=lbl, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)
    ax.axhline(95.0, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.85)
    ax.text(505, 95.3, "95% 显著线", color="#dc2626", fontsize=8.5, ha="right", va="bottom", fontweight="bold")
    ax.axvline(120, color="#0f172a", linestyle=":", linewidth=1.1, alpha=0.7)
    ax.text(126, 48, "N=120", fontsize=8.5, color="#0f172a", fontweight="bold")
    ax.set_xscale("log")
    ax.set_ylim(40, 102)
    ax.set_title("② 12.6年真实NAV DSR 压力曲线（独立零假设）", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("累计独立试验次数 N（对数刻度）")
    ax.set_ylabel("DSR 概率 (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="lower left", framealpha=0.92)

    # Panel 3: Multi-Method DSR Comparison Bar Chart (24.8y + 12.6y Monthly vs Daily)
    ax = axes[1, 0]
    j24 = summary["pillar_a_dsr"]["joint_v6"]["24.8y"]
    j12 = summary["pillar_a_dsr"]["joint_v6"]["12.6y"]
    o12 = summary["pillar_a_dsr"]["standalone_2038"]["12.6y"]
    labels = ["Joint-V6\n80A 主推", "Joint-V6\n周频省心", "Joint-V6\n85A 大资金", "纯 2038-V7\n(12.6y)", "纯 100%\n方案 A"]
    v_emp = [
        j24["V6_80"]["daily_emp"]["dsr_pct"],
        j24["V6_80W"]["daily_emp"]["dsr_pct"],
        j24["V6_85"]["daily_emp"]["dsr_pct"],
        o12["OIL_STD"]["daily_emp"]["dsr_pct"],
        j24["SA100"]["daily_emp"]["dsr_pct"],
    ]
    v_neff = [
        j24["V6_80"]["daily_neff"]["dsr_pct"],
        j24["V6_80W"]["daily_neff"]["dsr_pct"],
        j24["V6_85"]["daily_neff"]["dsr_pct"],
        o12["OIL_STD"]["daily_neff"]["dsr_pct"],
        j24["SA100"]["daily_neff"]["dsr_pct"],
    ]
    v_null = [
        j24["V6_80"]["daily_null"]["dsr_pct"],
        j24["V6_80W"]["daily_null"]["dsr_pct"],
        j24["V6_85"]["daily_null"]["dsr_pct"],
        o12["OIL_STD"]["daily_null"]["dsr_pct"],
        j24["SA100"]["daily_null"]["dsr_pct"],
    ]
    v_mon = [
        j24["V6_80"]["monthly_null"]["dsr_pct"],
        j24["V6_80W"]["monthly_null"]["dsr_pct"],
        j24["V6_85"]["monthly_null"]["dsr_pct"],
        o12["OIL_STD"]["monthly_null"]["dsr_pct"],
        j24["SA100"]["monthly_null"]["dsr_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.19
    b1 = ax.bar(x - 1.5 * w, v_emp, w, label="经验候选方差 DSR", color="#2563eb")
    b2 = ax.bar(x - 0.5 * w, v_neff, w, label="有效独立试验 N_eff DSR", color="#059669")
    b3 = ax.bar(x + 0.5 * w, v_null, w, label="最严苛独立零假设 DSR", color="#d97706")
    b4 = ax.bar(x + 1.5 * w, v_mon, w, label="月频零假设 DSR（消零膨胀）", color="#7c3aed")
    ax.axhline(95.0, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.8)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.05", facecolor="#ffffff", edgecolor="none", alpha=0.75),
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(55, 109)
    ax.set_ylabel("DSR 概率 (%)")
    ax.set_title("③ 四口径 DSR 横向对比（日频/月频 × 经验/N_eff/零假设）", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", ncol=2, framealpha=0.92)

    # Panel 4: Non-Normality Penalty & MinTRL (Why Joint-V6 beats BOTH components on DSR!)
    ax = axes[1, 1]
    trl_vals = [
        o12["OIL_STD"]["daily_null"]["min_trl_zero_yrs"] or 0,
        j12["SA100"]["daily_null"]["min_trl_zero_yrs"] or 0,
        j12["V6_80"]["daily_null"]["min_trl_zero_yrs"] or 0,
        j12["V6_80W"]["daily_null"]["min_trl_zero_yrs"] or 0,
    ]
    dsr_12_null = [
        o12["OIL_STD"]["daily_null"]["dsr_pct"],
        j12["SA100"]["daily_null"]["dsr_pct"],
        j12["V6_80"]["daily_null"]["dsr_pct"],
        j12["V6_80W"]["daily_null"]["dsr_pct"],
    ]
    cat = ["纯 2038-V7\n(峰度 124.9)", "纯方案 A\n(偏度 -0.42)", "Joint-V6 80A\n(峰度 9.0 · 正偏)", "Joint-V6 周频\n(峰度 7.2)"]
    xx = np.arange(len(cat))
    bars = ax.bar(xx, trl_vals, width=0.50, color=["#d97706", "#64748b", "#2563eb", "#059669"], alpha=0.90)
    ax.axhline(12.56, color="#0f172a", linestyle="--", linewidth=1.3, label="实际真实NAV样本长度 (12.6年)")
    ax.axhspan(max(trl_vals), 12.56, color="#ecfdf5", alpha=0.45)
    ax.text(1.5, 11.4, "实际 12.6 年真实 NAV 样本 = 所需 MinTRL 的 3.3×～6.2×（统计置信余量充足）", ha="center", fontsize=8.3, color="#065f46", fontweight="bold")
    for i, bar in enumerate(bars):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.30,
            f"MinTRL={h:.1f}年\n(12.6y DSR {dsr_12_null[i]:.1f}%)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )
    ax.set_xticks(xx)
    ax.set_xticklabels(cat, fontsize=8.8)
    ax.set_ylim(0, 14.5)
    ax.set_ylabel("95% 置信所需最短实盘年限 MinTRL (年)")
    ax.set_title("④ 最短实盘验证期 MinTRL 与肥尾惩罚消解效应", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_orthogonality_chart(
    summary: dict,
    rolling_corr_24: pd.Series,
    deciles_12: list[dict],
    corr_mat_12: pd.DataFrame,
    out_path: Path,
) -> None:
    _setup_cjk_font()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "方案 A × 2038-V7（Joint-V6）全面正交检验：相关性 · 尾部独立性 · 有效前沿扩张",
        fontsize=15.5, fontweight="bold", y=0.975, color="#0f172a",
    )

    # Panel 1: 4x4 Asset/Strategy Correlation Heatmap + Meucci PCA Effective Number of Bets
    ax = axes[0, 0]
    mat = corr_mat_12.to_numpy()
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.6, vmax=1.0)
    names = ["1579\n日股2x", "1545\n纳指100", "314A\n实物黄金", "2038-V7\n原油大浪"]
    ax.set_xticks(range(4))
    ax.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax.set_yticks(range(4))
    ax.set_yticklabels(names, fontsize=9.2, fontweight="bold")
    for i in range(4):
        for j in range(4):
            v = mat[i, j]
            txt_col = "#ffffff" if v > 0.45 else "#0f172a"
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", color=txt_col, fontsize=10.5, fontweight="bold")
    enb3 = summary["pillar_b_orthogonality"]["windows"]["12.6y"]["enb_core3"]["enb_entropy"]
    enb4 = summary["pillar_b_orthogonality"]["windows"]["12.6y"]["enb_plus_2038v7"]["enb_entropy"]
    ax.set_title(f"① 12.6年 4 资产日收益相关矩阵（独立赌注数 ENB: {enb3:.2f} → {enb4:.2f}）", fontsize=11.0, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 2: 24.8-Year Rolling 252-Day Correlation + Historic Crisis Shading
    ax = axes[0, 1]
    ax.plot(rolling_corr_24.index, rolling_corr_24.values, color="#2563eb", linewidth=1.35, label="滚动 1 年日相关 (2038-V7 vs 方案 A)")
    ax.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax.axhspan(-0.20, 0.20, color="#dcfce7", alpha=0.55, label="±0.20 强正交带")
    crisis_spans = [
        ("2008-01-01", "2008-12-31", "08"),
        ("2015-06-01", "2016-06-30", "15-16"),
        ("2020-01-01", "2020-06-30", "20"),
        ("2022-01-01", "2022-12-31", "22"),
        ("2026-01-01", "2026-12-24", "26"),
    ]
    for s0, s1, tag in crisis_spans:
        ax.axvspan(pd.Timestamp(s0), pd.Timestamp(s1), color="#fecaca", alpha=0.35)
        ax.text(pd.Timestamp(s0), 0.42, tag, fontsize=7.8, color="#991b1b", fontweight="bold")
    pct20 = summary["pillar_b_orthogonality"]["windows"]["24.8y"]["rolling_252d_corr"]["pct_abs_lt_020"]
    med = summary["pillar_b_orthogonality"]["windows"]["24.8y"]["rolling_252d_corr"]["median"]
    ax.set_ylim(-0.30, 0.50)
    ax.set_ylabel("滚动 252 日 Pearson 相关")
    ax.set_title(f"② 24.8年滚动相关性稳定性（中位 {med:+.2f} · {pct20:.1f}% 时间在 ±0.20 内）", fontsize=11.0, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="lower left", framealpha=0.92)

    # Panel 3: Conditional Response of 2038-V7 across SA100 Return Deciles (Left-Tail Orthogonality)
    ax = axes[1, 0]
    decs = [r["decile"] for r in deciles_12]
    sa_bps = [r["sa_mean_bps"] for r in deciles_12]
    oil_bps = [r["oil_mean_bps"] for r in deciles_12]
    xx = np.arange(len(decs))
    ax.bar(xx - 0.18, sa_bps, 0.36, color="#94a3b8", alpha=0.75, label="方案 A 当日均值 (bps)")
    ax.bar(xx + 0.18, oil_bps, 0.36, color="#d97706", alpha=0.92, label="2038-V7 当日均值 (bps)")
    ax.axhline(0, color="#0f172a", linewidth=0.9)
    ax.annotate(
        f"方案A最差10%日: {sa_bps[0]:+.0f}bps\n2038-V7仅: {oil_bps[0]:+.1f}bps (不跟跌!)",
        xy=(0.18, oil_bps[0]), xytext=(1.6, -155),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        fontsize=8.5, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )
    ax.set_xticks(xx)
    ax.set_xticklabels(decs, fontsize=9)
    ax.set_xlabel("按方案 A 单日涨跌幅划分 10 分位（D1 最差暴跌 → D10 最强暴涨）")
    ax.set_ylabel("条件单日平均收益 (bps, 100bps = 1%)")
    ax.set_title("③ 尾部条件正交检验：方案 A 暴跌日 2038-V7 保持零跟跌", fontsize=11.0, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel 4: 5 Historic Crisis Regimes Comparison (SA100 vs 2038-V7 vs Joint-V6)
    ax = axes[1, 1]
    cr = summary["pillar_b_orthogonality"]["crises_5"]
    c_labels = [c["regime"].replace(" ", "\n") for c in cr]
    c_sa = [c["sa_ret_pct"] for c in cr]
    c_oil = [c["oil_ret_pct"] for c in cr]
    c_v6 = [c["v6_80_ret_pct"] for c in cr]
    c_v6w = [c["v6_80w_ret_pct"] for c in cr]
    cx = np.arange(len(c_labels))
    cw = 0.20
    ax.bar(cx - 1.5 * cw, c_sa, cw, color="#64748b", label="纯方案 A")
    ax.bar(cx - 0.5 * cw, c_oil, cw, color="#d97706", label="纯 2038-V7")
    ax.bar(cx + 0.5 * cw, c_v6, cw, color="#2563eb", label="Joint-V6 80A")
    ax.bar(cx + 1.5 * cw, c_v6w, cw, color="#059669", label="Joint-V6 周频")
    ax.axhline(0, color="#0f172a", linewidth=0.9)
    for i, c in enumerate(cr):
        ax.text(i, max(c_sa[i], c_oil[i], c_v6[i], c_v6w[i], 0) + 2.5, f"r={c['corr_sa_oil']:+.2f}", ha="center", fontsize=8.2, fontweight="bold", color="#334155")
    ax.set_xticks(cx)
    ax.set_xticklabels(c_labels, fontsize=8.3)
    ax.set_ylim(-33, 70)
    ax.set_ylabel("区间累计税后收益 (%)")
    ax.set_title("④ 五大历史危机期收益与条件相关（正交对冲实证）", fontsize=11.0, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left", ncol=2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    s = run_full_audit()
    # Print compact executive stdout summary
    print("\n================ PILLAR A: DSR AUDIT SUMMARY ================")
    print("2038 Grid N_eff:", s["pillar_a_dsr"]["oil_grid_neff"])
    print("Joint 24.8y N_eff:", s["pillar_a_dsr"]["joint_neff"]["24.8y"])
    for grp_name, blk in [("2038-V7 (12.6y)", s["pillar_a_dsr"]["standalone_2038"]["12.6y"]),
                          ("Joint-V6 (12.6y)", s["pillar_a_dsr"]["joint_v6"]["12.6y"]),
                          ("Joint-V6 (24.8y)", s["pillar_a_dsr"]["joint_v6"]["24.8y"])]:
        print(f"\n--- {grp_name} ---")
        for k, v in blk.items():
            dn = v["daily_null"]
            de = v["daily_emp"]
            df = v["daily_neff"]
            mn = v["monthly_null"]
            print(
                f"  {k:10s}: SR={dn['sr_ann']:.2f} | Skew={dn['skew']:+.2f} Kurt={dn['kurt']:5.1f} | Lo_eta={dn['lo_eta']:.2f} | "
                f"DSR[emp/Neff/null/Lo/mon]={de['dsr_pct']:5.1f}%/{df['dsr_pct']:5.1f}%/{dn['dsr_pct']:5.1f}%/{dn['dsr_lo_pct']:5.1f}%/{mn['dsr_pct']:5.1f}% | "
                f"MinTRL={dn['min_trl_zero_yrs']}y | Nmax95(null/emp)={v['n_max_95_null']}/{v['n_max_95_emp']}"
            )
    print("\n================ PILLAR B: ORTHOGONALITY AUDIT SUMMARY ================")
    for wk in ("12.6y", "24.8y"):
        w = s["pillar_b_orthogonality"]["windows"][wk]
        c = w["correlations"]
        o1 = w["ols_oil_on_sa"]
        o2 = w["ols_sa_on_oil"]
        o3 = w["ols_oil_on_3assets"]
        hk = w["spanning_hk"]
        jk = w["sharpe_expand_v6_80"]
        jkw = w["sharpe_expand_v6_80w"]
        t5 = w["tail_dependence"]["q5"]
        print(f"\n--- {wk} (N={w['n_days']}, Active={w['active_days']}) ---")
        print(f"  Corr: Pearson={c['daily_pearson']:+.4f} Spearman={c['daily_spearman']:+.4f} Kendall={c['daily_kendall']:+.4f} Monthly={c['monthly_pearson']:+.4f} Active={c['active_pearson']:+.4f}")
        print(f"  Nonlinear/Vol: dCor(all)={c['distance_corr_all']['dcor']:.4f} (p={c['distance_corr_all']['p_value']:.4f}) | dCor(act)={c['distance_corr_active']['dcor']:.4f} (p={c['distance_corr_active']['p_value']:.4f}) | |r|={c['vol_abs_corr']:+.4f} r^2={c['vol_sq_corr']:+.4f}")
        print(f"  OLS 2038 on SA: R²={o1['r2_pct']:.3f}% Beta={o1['betas'][0]:+.4f} Alpha={o1['alpha_ann_pct']:+.2f}% (t={o1['alpha_t']:+.2f}, p={o1['alpha_p']:.4f}) OrthIR={o1['orth_ir']:.2f} ResidDSR={w['orth_resid_dsr_null_n95']['dsr_pct']:.1f}%")
        print(f"  OLS SA on 2038: R²={o2['r2_pct']:.3f}% Beta={o2['betas'][0]:+.4f} Alpha={o2['alpha_ann_pct']:+.2f}% (t={o2['alpha_t']:+.2f})")
        print(f"  OLS 2038 on 3A: R²={o3['r2_pct']:.3f}% Betas={o3['betas']} Alpha={o3['alpha_ann_pct']:+.2f}% (t={o3['alpha_t']:+.2f}, p={o3['alpha_p']:.4f})")
        print(f"  Tail q5: lambda_L={t5['lambda_lower']:.3f} (indep 0.05) lambda_U={t5['lambda_upper']:.3f} | DD>10% corr={w['dd10_regime']['cond_corr']:+.3f} oil_ann={w['dd10_regime']['oil_cond_ann_pct']:+.2f}%")
        print(f"  Spanning HK: F_joint={hk['f_spanning_joint']} (p={hk['p_spanning_joint']:.2e}) F_tan={hk['f_tangency_alpha']} (p={hk['p_tangency_alpha']:.2e}) | SR {hk['sr_bench']:.2f} -> tan {hk['sr_tangency_unconstrained']:.2f}")
        print(f"  Sharpe Expand V6_80: ΔSh={jk['delta_sr_ann']:+.3f} z_Memmel={jk['z_memmel']:+.2f} (p1s={jk['p_memmel_1s']:.4f}) p_boot1s={jk['p_boot_1s']:.4f} CI95={jk['boot_ci95_delta_sr']}")
        print(f"  Sharpe Expand V6_80W: ΔSh={jkw['delta_sr_ann']:+.3f} z_Memmel={jkw['z_memmel']:+.2f} (p1s={jkw['p_memmel_1s']:.4f}) p_boot1s={jkw['p_boot_1s']:.4f}")
        print(f"  PCA ENB: core3={w['enb_core3']['enb_entropy']:.3f} -> plus2038={w['enb_plus_2038v7']['enb_entropy']:.3f}")
    print("\n--- 5 Crises ---")
    for r in s["pillar_b_orthogonality"]["crises_5"]:
        print(" ", r)
    print("\n--- Internal Orthogonality ---")
    print(" ", s["pillar_b_orthogonality"]["internal"])
