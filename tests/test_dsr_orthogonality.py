"""CI-safe mathematical & audit-integrity tests for research/dsr_orthogonality_audit.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = ROOT / "research"
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

import dsr_orthogonality_audit as audit  # noqa: E402


def test_dsr_mathematical_invariants_and_autocorr_penalty() -> None:
    rng = np.random.default_rng(7)
    iid = rng.normal(0.0006, 0.01, size=2500)

    # 1) At N=1, SR* == 0 so DSR == PSR identically
    m1 = audit.compute_dsr_metrics(iid, n_trials=1, sr_trials_var=None)
    assert m1["sr_star_ann"] == 0.0
    assert m1["dsr_pct"] == pytest.approx(m1["psr_pct"], abs=1e-6)

    # 2) Strict monotonicity in trial count N
    m10 = audit.compute_dsr_metrics(iid, n_trials=10, sr_trials_var=None)
    m100 = audit.compute_dsr_metrics(iid, n_trials=100, sr_trials_var=None)
    m500 = audit.compute_dsr_metrics(iid, n_trials=500, sr_trials_var=None)
    assert m1["dsr_pct"] > m10["dsr_pct"] > m100["dsr_pct"] > m500["dsr_pct"]
    assert 0.0 < m10["sr_star_ann"] < m100["sr_star_ann"] < m500["sr_star_ann"]

    # 3) Breakeven trial budget boundary is exact
    n_max = audit.breakeven_trials(iid, target_dsr=0.90, sr_trials_var=None)
    assert n_max >= 1
    assert audit.compute_dsr_metrics(iid, n_trials=n_max, sr_trials_var=None)["dsr_pct"] >= 90.0
    assert audit.compute_dsr_metrics(iid, n_trials=n_max + 1, sr_trials_var=None)["dsr_pct"] < 90.0

    # 4) Positive AR(1) serial correlation increases Lo (2002) eta and lowers Lo-adjusted DSR
    ar = np.zeros(2500)
    eps = rng.normal(0.0004, 0.008, size=2500)
    for i in range(1, 2500):
        ar[i] = 0.45 * ar[i - 1] + eps[i]
    m_ar = audit.compute_dsr_metrics(ar, n_trials=20, sr_trials_var=None)
    assert m_ar["lo_eta"] > 1.5
    assert m_ar["dsr_lo_pct"] < m_ar["dsr_pct"]


def test_effective_trials_correlated_vs_orthogonal() -> None:
    rng = np.random.default_rng(11)
    base = rng.normal(0.0, 0.01, size=(1000, 1))
    # Perfectly identical candidates -> N_eff collapses to 1
    ident = np.repeat(base, 10, axis=1)
    e_id = audit.effective_trials_from_matrix(ident, raw_n=100.0)
    assert e_id["n_eff_corr"] == pytest.approx(1.0, abs=0.1)
    assert e_id["participation_ratio"] == pytest.approx(1.0, abs=0.05)

    # Orthogonal independent candidates -> N_eff ≈ raw_n
    indep = rng.normal(0.0, 0.01, size=(2000, 8))
    e_in = audit.effective_trials_from_matrix(indep, raw_n=100.0)
    assert e_in["n_eff_corr"] > 90.0
    assert e_in["participation_ratio"] > 7.5


def test_orthogonality_detectors_catch_nonlinear_and_confirm_spanning() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=600)

    # 1) Quadratic nonlinear coupling y = x^2: linear Pearson ≈ 0, but dCor MUST catch it!
    y_quad = x ** 2 + rng.normal(0.0, 0.25, size=600)
    pear = float(np.corrcoef(x, y_quad)[0, 1])
    dc_quad = audit.distance_correlation_test(x, y_quad, n_perm=150, max_n=600, seed=1)
    assert abs(pear) < 0.15
    assert dc_quad["dcor"] > 0.35
    assert dc_quad["p_value"] < 0.02

    # 2) Truly independent series: dCor small & non-significant, OLS R^2 < 1%, HK Spanning rejects H0
    x_bench = rng.normal(0.0004, 0.01, size=2000)
    y_orth = rng.normal(0.0007, 0.01, size=2000)
    ols = audit.ols_newey_west(y_orth, x_bench, maxlags=5)
    assert ols["r2_pct"] < 1.0
    assert ols["alpha_ann_pct"] > 5.0
    assert ols["alpha_p"] < 0.05

    hk = audit.huberman_kandel_spanning_test(x_bench, y_orth)
    assert hk["p_spanning_joint"] < 1e-4
    assert hk["sr_tangency_unconstrained"] > hk["sr_bench"] + 0.3

    # 3) PCA Effective Number of Bets increases when adding an orthogonal column
    df3 = pd.DataFrame({
        "a": x_bench,
        "b": 0.85 * x_bench + rng.normal(0, 0.005, size=2000),
        "c": rng.normal(0, 0.01, size=2000),
    })
    df4 = df3.assign(d=y_orth)
    enb3 = audit.effective_number_of_bets(df3)["enb_entropy"]
    enb4 = audit.effective_number_of_bets(df4)["enb_entropy"]
    assert enb4 > enb3 + 0.7


def test_committed_dsr_and_orthogonality_summary_artifacts() -> None:
    summary_p = RESEARCH_DIR / "dsr_orthogonality_summary.json"
    c5 = ROOT / "reports" / "charts" / "chart5_dsr_audit.png"
    c6 = ROOT / "reports" / "charts" / "chart6_orthogonality_audit.png"
    rep = ROOT / "reports" / "方案A与2038_V7_全面DSR与正交检验审计报告.md"

    assert summary_p.exists()
    assert c5.exists() and c5.stat().st_size > 50_000
    assert c6.exists() and c6.stat().st_size > 50_000
    assert rep.exists() and rep.stat().st_size > 2_000

    data = json.loads(summary_p.read_text(encoding="utf-8"))
    json.dumps(data, allow_nan=False)

    # Key audited DSR invariants
    j24 = data["pillar_a_dsr"]["joint_v6"]["24.8y"]
    assert j24["V6_80"]["daily_null"]["dsr_pct"] >= 94.5
    assert j24["V6_80W"]["daily_null"]["dsr_pct"] >= 95.5
    assert j24["V6_80"]["daily_emp"]["dsr_pct"] >= 99.5
    assert j24["V6_80"]["daily_null"]["dsr_pct"] > j24["SA100"]["daily_null"]["dsr_pct"] + 12.0

    # Key audited Orthogonality invariants
    w12 = data["pillar_b_orthogonality"]["windows"]["12.6y"]
    w24 = data["pillar_b_orthogonality"]["windows"]["24.8y"]
    assert abs(w12["correlations"]["daily_pearson"]) < 0.10
    assert abs(w24["correlations"]["daily_pearson"]) < 0.08
    assert w12["ols_oil_on_sa"]["r2_pct"] < 1.0
    assert w24["ols_oil_on_sa"]["r2_pct"] < 0.5
    assert w12["ols_oil_on_sa"]["alpha_p"] < 0.005
    assert w24["ols_oil_on_sa"]["alpha_p"] < 0.01
    assert w12["spanning_hk"]["p_spanning_joint"] < 1e-6
    assert w12["enb_plus_2038v7"]["enb_entropy"] > w12["enb_core3"]["enb_entropy"] + 0.7
