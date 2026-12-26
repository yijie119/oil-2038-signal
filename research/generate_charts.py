"""Generate 4 publication-grade 300 DPI Chinese backtest, red-team, multi-cycle & synergy charts for Scheme 2038 V5."""
from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import backtest as bt  # noqa: E402
from redteam import FULL_START, IS_END, METRICS_END, OOS_START, PRE_START, PRESET_KEYS  # noqa: E402

CHART_DIR = ROOT / "reports" / "charts"

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFC"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.35
plt.rcParams["grid.linestyle"] = "--"


def _load_scheme_a_equity(start: str, end: str) -> pd.Series | None:
    sa_bt_path = ROOT.parent / "scheme-a-signal" / "research" / "backtest.py"
    sa_data = sa_bt_path.parent / "data"
    if not (sa_bt_path.exists() and (sa_data / "1579.csv").exists() and (sa_data / "NDX.csv").exists()):
        return None
    spec = importlib.util.spec_from_file_location("scheme_a_bt_chart", sa_bt_path)
    if spec is None or spec.loader is None:
        return None
    sabt = importlib.util.module_from_spec(spec)
    sys.modules["scheme_a_bt_chart"] = sabt
    spec.loader.exec_module(sabt)
    m_sa = sabt.load_market(jp="1579", lev=2.0, jp_fee=0.0099, real_etf=True)
    p_sa = sabt.Params(horizons=(63, 126, 252), blend=((252,),))
    return sabt.run(m_sa, p_sa, start, end).equity


def _blend_curve(eq_core: pd.Series, eq_oil: pd.Series, w_oil: float) -> tuple[pd.Series, dict]:
    idx = eq_core.index.intersection(eq_oil.index)
    rc = eq_core.reindex(idx).pct_change().fillna(0.0)
    ro = eq_oil.reindex(idx).pct_change().fillna(0.0)
    w_core = 1.0 - w_oil
    q_id = idx.year * 4 + (idx.month - 1) // 3
    vc, vo = w_core, w_oil
    eq_p = np.empty(len(idx))
    for i in range(len(idx)):
        vc *= 1.0 + float(rc.iloc[i])
        vo *= 1.0 + float(ro.iloc[i])
        tot = vc + vo
        if i > 0 and q_id[i] != q_id[i - 1] and 0.0 < w_oil < 1.0:
            tot -= abs(vo - tot * w_oil) * 0.0010
            vc = tot * w_core
            vo = tot * w_oil
        eq_p[i] = tot
    sp = pd.Series(eq_p * 100.0, index=idx)  # 100 万円起
    yrs = (idx[-1] - idx[0]).days / 365.25
    cagr = (eq_p[-1] ** (1.0 / yrs) - 1.0) * 100.0
    mdd = float((sp / sp.cummax() - 1.0).min() * 100.0)
    rp = sp.pct_change().dropna()
    sh = float(rp.mean() / rp.std(ddof=1) * math.sqrt(bt.TRADING_DAYS_PER_YEAR))
    return sp, {"cagr": cagr, "mdd": mdd, "sharpe": sh, "corr": float(rc.corr(ro))}


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    m_nav = bt.load_market("nav", gap_proxy=False)
    m_open = bt.load_market("nav", gap_proxy=True)
    m_syn = bt.load_market("synthetic_long")

    presets = {k: bt.make_preset_params(k) for k in PRESET_KEYS}
    res = {k: bt.run(m_nav, p, FULL_START, METRICS_END) for k, p in presets.items()}
    res["V4_STD"] = bt.run(m_nav, bt.make_preset_params("V4_STD"), FULL_START, METRICS_END)
    res["V4_WEEKLY"] = bt.run(m_nav, bt.make_preset_params("V4_WEEKLY"), FULL_START, METRICS_END)
    res["V3_STD"] = bt.run(m_nav, bt.make_preset_params("V3_STD"), FULL_START, METRICS_END)
    res["V2_STD"] = bt.run(m_nav, bt.make_preset_params("V2_STD"), FULL_START, METRICS_END)
    res["V1_STD"] = bt.run(m_nav, bt.make_preset_params("V1_STD"), FULL_START, METRICS_END)
    res["BH100"] = bt.buy_hold(m_nav, FULL_START, METRICS_END, weight=1.0)

    def lbl(title: str, r: bt.Result) -> str:
        return f"{title}（年化 {r.cagr()*100:+.2f}% / MDD {r.maxdd()*100:.1f}% / Sh {r.sharpe():.2f} / Cm {r.calmar():.2f}）"

    # ==========================================================
    # Chart 1: 12.6-Year Equity Curve (Log) + Dynamic Drawdown
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 9.0), gridspec_kw={"height_ratios": [2.25, 1]}, sharex=True)
    specs = [
        ("OIL_STD", "V5 2038-Std（均衡主推 · 50%硬顶 · 四阶段递进止盈）", "#d97706", 2.7, "-"),
        ("OIL_AGG", "V5 2038-Agg（进攻卫星 · 70%硬顶 · 四阶段递进止盈）", "#dc2626", 2.1, "-"),
        ("OIL_SNIPER", "V5 2038-Sniper（双门控严选 · 60%硬顶 · Cm 1.20）", "#059669", 1.9, "-."),
        ("OIL_WEEKLY", "V5 2038-W（周频+日度逆指値 · 50%硬顶 · MDD -12.5%）", "#2563eb", 1.85, "--"),
        ("V4_STD", "参照：上代 V4（三阶段波动自适应）", "#9333ea", 1.35, ":"),
        ("V3_STD", "参照：V3（固定1.35×SMA60）", "#0f766e", 1.2, ":"),
        ("V2_STD", "参照：V2（大浪旧版）", "#0284c7", 1.15, ":"),
        ("BH100", "基准：买入持有 100% 2038.T", "#64748b", 1.35, "-"),
    ]
    for k, title, col, lw, ls in specs:
        r = res[k]
        s = r.equity / 1e4
        ax1.plot(s.index, s.values, label=lbl(title, r), color=col, linewidth=lw, linestyle=ls)
        dd = (s / s.cummax() - 1.0) * 100.0
        ax2.plot(dd.index, dd.values, color=col, linewidth=lw * 0.85, linestyle=ls)

    ax1.axvline(pd.Timestamp(OOS_START), color="#0f172a", linestyle="--", linewidth=1.2, alpha=0.65)
    ax1.text(pd.Timestamp("2021-02-15"), 880, "← 设计期 (2014–2020) | 样本外验证 (2021–2026) →", fontsize=9, fontweight="bold", color="#0f172a")
    ax1.set_yscale("log")
    ax1.set_ylabel("税后账户市值（万円，对数坐标，起始 100 万）", fontsize=10.5, fontweight="bold")
    ax1.set_title("方案 2038 V5「四阶段递进止盈 + 周频逆指値大3/大5浪模型」（特定口座 20.315% 税后）· 12.6 年净值与回撤", fontsize=12.0, fontweight="bold", pad=12)
    ax1.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94)
    ax1.set_yticks([1, 5, 20, 50, 100, 200, 500, 1000])
    ax1.get_yaxis().set_major_formatter(mticker.ScalarFormatter())

    crises = [
        ("2014-06-15", "2016-02-12", "2014-16 油崩\n(-96%)"),
        ("2018-10-04", "2018-12-28", "18Q4\n(自适应锁半)"),
        ("2020-01-06", "2020-05-29", "2020 负油价\n(-94%)"),
        ("2025-01-15", "2025-12-30", "2025 震荡熊\n(V5空仓97%)"),
    ]
    for s_dt, e_dt, txt in crises:
        for ax in (ax1, ax2):
            ax.axvspan(pd.Timestamp(s_dt), pd.Timestamp(e_dt), color="#cbd5e1", alpha=0.28)
        ax2.text(pd.Timestamp(s_dt), -95, txt, fontsize=7.8, color="#475569", ha="left", va="bottom")

    ax2.set_ylabel("动态回撤 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(-102, 4)
    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(CHART_DIR / "chart1_equity_and_drawdown.png", dpi=300)
    plt.close(fig)

    # ==========================================================
    # Chart 2: V5 4-Phase Progressive Harvest Exposure + Yearly Returns
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.6), gridspec_kw={"height_ratios": [1.18, 1]})
    r_std = res["OIL_STD"]
    w_pct = r_std.weights * 100.0
    nav_s = pd.Series(m_nav.close, index=m_nav.days)
    sma60 = nav_s.rolling(60).mean()
    eff_clx = pd.Series(bt.adaptive_climax_threshold(m_nav.close, 1.35, 60, 0.65, 0.25), index=m_nav.days)
    sup_flag = (nav_s > sma60 * 1.60).shift(1, fill_value=False).reindex(w_pct.index, fill_value=False).to_numpy(dtype=bool)
    clx_flag = (nav_s > sma60 * eff_clx).shift(1, fill_value=False).reindex(w_pct.index, fill_value=False).to_numpy(dtype=bool)
    cyc_flag = (nav_s > nav_s.rolling(200).mean() * 1.75).shift(1, fill_value=False).reindex(w_pct.index, fill_value=False).to_numpy(dtype=bool)
    w_vals = w_pct.to_numpy(dtype=float)
    in_mkt = w_vals > 1.0
    p4 = in_mkt & sup_flag
    p3 = in_mkt & (~sup_flag) & clx_flag
    p2 = in_mkt & (~sup_flag) & (~clx_flag) & cyc_flag
    p1 = in_mkt & (~p4) & (~p3) & (~p2)

    ax1.fill_between(w_pct.index, 0, np.where(p1, w_vals, 0.0), color="#d97706", alpha=0.78, label="阶段1 大3浪满格主升（50% / 单引擎 25%）")
    ax1.fill_between(w_pct.index, 0, np.where(p2, w_vals, 0.0), color="#2563eb", alpha=0.78, label="阶段2 周期高位降速（>1.75×SMA200 → 35%）")
    ax1.fill_between(w_pct.index, 0, np.where(p3, w_vals, 0.0), color="#dc2626", alpha=0.80, label="阶段3 大5浪自适应锁半（min(1.35, 1+0.65×RV60) → 25%+L5）")
    ax1.fill_between(w_pct.index, 0, np.where(p4, w_vals, 0.0), color="#7e22ce", alpha=0.92, label="阶段4 V5 极端战飙四分锁利（>1.60×SMA60 → 12.5%+L5，锁75%现金）")
    ax1.fill_between(w_pct.index, w_vals, 100.0, color="#cbd5e1", alpha=0.38, label=f"日元现金防线（{100 - r_std.time_in_market()*100:.1f}% 天数满格空仓）")
    ax1.axhline(50, color="#92400e", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.axvline(pd.Timestamp("2020-03-09"), color="#dc2626", linestyle=":", linewidth=1.3)
    ax1.annotate("2018-10-03 崩盘前夜\n自适应 2.3σ 精准半仓+L5\nIS回撤压至 -10.0%",
                 xy=(pd.Timestamp("2018-10-03"), 27), xytext=(pd.Timestamp("2015-03-01"), 63),
                 fontsize=8.0, fontweight="bold", color="#991b1b",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax1.annotate("2020-03-09 (-69.8%)\n提前空仓 0% 躲过", xy=(pd.Timestamp("2020-03-09"), 2),
                 xytext=(pd.Timestamp("2019-05-01"), 58), fontsize=8.1, fontweight="bold", color="#b91c1c",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax1.annotate("2022-03 俄乌 & 2026-03 战飙\nV5 阶段4 (>1.60×SMA60) 锁利75%现金\n2022 +52.3% (超V4 +5.3pp) · 俄乌段回撤 -8.6%",
                 xy=(pd.Timestamp("2022-03-09"), 15), xytext=(pd.Timestamp("2022-09-15"), 63),
                 fontsize=8.0, fontweight="bold", color="#6b21a8",
                 arrowprops=dict(arrowstyle="->", color="#7e22ce", lw=1.3))
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("仓位比例 (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("方案 2038-Std（V5）四阶段递进止盈出击图谱：50% → 35% → 25% → 12.5%（极端战飙锁定 75% 利润）", fontsize=11.6, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", ncol=2)
    ax1.xaxis.set_major_locator(mdates.YearLocator(1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    years = list(range(2014, 2027))
    def yr_rets(r: bt.Result) -> list[float]:
        out = []
        eq = r.equity
        for y in years:
            sub = eq.loc[str(y)]
            prev = eq.loc[:f"{y-1}-12-31"].iloc[-1] if y > 2014 else sub.iloc[0]
            out.append((sub.iloc[-1] / prev - 1.0) * 100.0)
        return out

    x = np.arange(len(years))
    w_bar = 0.21
    b_v5 = yr_rets(res["OIL_STD"])
    b_v4 = yr_rets(res["V4_STD"])
    b_v3 = yr_rets(res["V3_STD"])
    b_bh = yr_rets(res["BH100"])
    ax2.bar(x - 1.5 * w_bar, b_v5, width=w_bar, label="V5 2038-Std（四阶段主推 · 10/13正年）", color="#d97706")
    ax2.bar(x - 0.5 * w_bar, b_v4, width=w_bar, label="V4 2038-Std（三阶段上代）", color="#9333ea", alpha=0.78)
    ax2.bar(x + 0.5 * w_bar, b_v3, width=w_bar, label="V3 2038-Std（固定1.35x）", color="#0f766e", alpha=0.72)
    ax2.bar(x + 1.5 * w_bar, b_bh, width=w_bar, label="买入持有 100% 2038", color="#94a3b8")
    ax2.axhline(0, color="#0f172a", linewidth=0.9)
    for xi, v in zip(x - 1.5 * w_bar, b_v5):
        ax2.text(xi, v + (3.2 if v >= 0 else -10), f"{v:+.0f}%", ha="center", fontsize=7.3, fontweight="bold", color="#92400e")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(y) for y in years])
    ax2.set_ylabel("自然年税后收益率 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("2014–2026 逐年税后收益对照：V5 在 2022 (+52.3% vs V4 +47.0%) 与 2026 (+44.2% vs +41.5%) 精准落袋极端战飙红利", fontsize=10.9, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", ncol=2)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "chart2_exposure_and_annual.png", dpi=300)
    plt.close(fig)

    # ==========================================================
    # Chart 3: V5 Red-Team Audit Dashboard (Delay/Cost + V5 Phase-4 25pp Plateau + V1->V5 Frontier)
    # ==========================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.3))
    p_std = presets["OIL_STD"]

    # Panel A: Friction & Delay resilience
    labels_a = ["0.01%成本", "0.05%成本", "0.10%基准", "0.20%成本", "0.30%成本", "0.50%极端", "T-Open跳空", "真晚1天", "真晚2天"]
    vals_a = [
        bt.run(m_nav, replace(p_std, cost=0.0001), FULL_START, METRICS_END).cagr() * 100,
        bt.run(m_nav, replace(p_std, cost=0.0005), FULL_START, METRICS_END).cagr() * 100,
        bt.run(m_nav, replace(p_std, cost=0.0010), FULL_START, METRICS_END).cagr() * 100,
        bt.run(m_nav, replace(p_std, cost=0.0020), FULL_START, METRICS_END).cagr() * 100,
        bt.run(m_nav, replace(p_std, cost=0.0030), FULL_START, METRICS_END).cagr() * 100,
        bt.run(m_nav, replace(p_std, cost=0.0050), FULL_START, METRICS_END).cagr() * 100,
        bt.run(m_open, p_std, FULL_START, METRICS_END).cagr() * 100,
        bt.run(m_nav, replace(p_std, delay=1), FULL_START, METRICS_END).cagr() * 100,
        bt.run(m_nav, replace(p_std, delay=2), FULL_START, METRICS_END).cagr() * 100,
    ]
    colors_a = ["#1d4ed8"] * 6 + ["#059669", "#d97706", "#ea580c"]
    bars = axes[0].barh(labels_a[::-1], vals_a[::-1], color=colors_a[::-1], alpha=0.88)
    for b, v in zip(bars, vals_a[::-1]):
        axes[0].text(v + 0.22, b.get_y() + b.get_height() / 2, f"{v:+.2f}%", va="center", fontsize=8.2, fontweight="bold")
    axes[0].set_xlim(0, 17.5)
    axes[0].set_xlabel("全期税后年化收益率 (%)")
    axes[0].set_title("红队 A：V5 滑点摩擦与真晚 1~2 天抗压", fontsize=10.5, fontweight="bold")

    # Panel B: V5 Phase-4 Super-Climax 25pp Ultra-Flat Plateau (1.50x .. 1.75x + V4 None)
    sm_vals = [1.50, 1.55, 1.60, 1.65, 1.70, 1.75, None]
    sm_labels = ["1.50x", "1.55x", "1.60x\n(V5)", "1.65x", "1.70x", "1.75x", "无P4\n(V4)"]
    p_cagr, p_sh, p_cm = [], [], []
    for smv in sm_vals:
        shl = replace(p_std.blend[0], super_climax_mult=smv)
        sma = replace(p_std.blend[1], super_climax_mult=smv)
        rf = bt.run(m_nav, replace(p_std, blend=(shl, sma)), FULL_START, METRICS_END)
        p_cagr.append(rf.cagr() * 100)
        p_sh.append(rf.sharpe())
        p_cm.append(rf.calmar())
    xb = np.arange(len(sm_vals))
    axb2 = axes[1].twinx()
    l1 = axes[1].plot(xb, p_cagr, marker="o", color="#d97706", linewidth=2.3, label="全期税后年化 (%) [左轴]")
    l2 = axb2.plot(xb, p_sh, marker="s", color="#7e22ce", linewidth=2.1, linestyle="--", label="全期夏普比率 (Sharpe) [右轴]")
    l3 = axb2.plot(xb, p_cm, marker="^", color="#059669", linewidth=2.0, label="全期卡玛比率 (Calmar) [右轴]")
    axes[1].axvspan(0, 5, color="#f3e8ff", alpha=0.45)
    axes[1].axvline(2, color="#7e22ce", linestyle=":", linewidth=1.4)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(sm_labels, fontsize=7.8)
    axes[1].set_xlabel("V5 阶段4 极端战飙锁利阈值（Close / SMA60）")
    axes[1].set_ylabel("全期税后年化 (%)", color="#b45309")
    axb2.set_ylabel("夏普 / 卡玛比率", color="#059669")
    axes[1].set_ylim(13.2, 14.45)
    axb2.set_ylim(0.88, 1.11)
    lns = l1 + l2 + l3
    axes[1].legend(lns, [l.get_label() for l in lns], loc="lower left", fontsize=7.2, frameon=True, facecolor="white")
    axes[1].set_title("红队 B：V5 阶段4 25pp 超宽平稳高原", fontsize=10.5, fontweight="bold")

    # Panel C: V1 -> V2 -> V3 -> V4 -> V5 Risk-Return Frontier & Anti-Overfit Callout
    pts = [
        ("V1", res["V1_STD"], "#7c3aed", "D", 65, (2.2, 0.7)),
        ("V2", res["V2_STD"], "#0284c7", "s", 70, (2.2, -1.6)),
        ("V3", res["V3_STD"], "#0f766e", "o", 70, (3.2, -1.6)),
        ("V4", res["V4_STD"], "#9333ea", "o", 75, (4.3, -0.5)),
        ("V5 Std", res["OIL_STD"], "#d97706", "*", 260, (2.4, 0.75)),
        ("V5 W+逆指", res["OIL_WEEKLY"], "#2563eb", "P", 115, (-0.3, -1.75)),
        ("V5 Sniper", res["OIL_SNIPER"], "#059669", "o", 110, (1.8, 0.75)),
        ("V5 Agg", res["OIL_AGG"], "#dc2626", "^", 125, (-1.0, -0.5)),
    ]
    for name, rr, col, mk, sz, (dx, dy) in pts:
        mx = abs(rr.maxdd() * 100)
        my = rr.cagr() * 100
        axes[2].scatter(mx, my, c=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.8)
        axes[2].annotate(f"{name}\nSh {rr.sharpe():.2f}", xy=(mx, my), xytext=(mx + dx, my + dy),
                         fontsize=7.3, fontweight="bold", color=col)
    for k_a, k_b, col, lw, ls in [
        ("V1_STD", "V2_STD", "#475569", 1.2, "--"),
        ("V2_STD", "V3_STD", "#0f766e", 1.3, "-"),
        ("V3_STD", "V4_STD", "#9333ea", 1.5, "-"),
        ("V4_STD", "OIL_STD", "#b45309", 2.0, "-"),
    ]:
        axes[2].annotate("", xy=(abs(res[k_b].maxdd()*100), res[k_b].cagr()*100),
                         xytext=(abs(res[k_a].maxdd()*100), res[k_a].cagr()*100),
                         arrowprops=dict(arrowstyle="->", color=col, lw=lw, ls=ls))
    axes[2].set_xlim(7.2, 41)
    axes[2].set_ylim(8.2, 22.0)
    axes[2].invert_xaxis()
    axes[2].set_xlabel("最大回撤幅度 |MDD| (%)  ← 越靠右越安全")
    axes[2].set_ylabel("全期税后年化收益率 (%)")
    axes[2].text(39.8, 21.4, "V5 机构级防过拟合 & SPA:\n• CSCV PBO = 12.7% (↓6.0pp)\n• Hansen SPA p = 0.0042 (M=72)\n• DSR(N=65) = 99.8% / 零 86.1%\n• Sortino 1.63 · CVaR99 -3.95%",
                 fontsize=7.2, bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.96),
                 va="top", ha="left")
    axes[2].set_title("红队 C：V1 → V5 效率前沿与周频跃迁", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(CHART_DIR / "chart3_redteam_audit.png", dpi=300)
    plt.close(fig)

    # ==========================================================
    # Chart 4: 24.8-Year Multi-Cycle + Real scheme-a-signal Portfolio Synergy
    # ==========================================================
    fig = plt.figure(figsize=(14.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.22)
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    # Top panel: 24.8-Year (2002-03 .. 2026-12) Multi-Cycle Curve
    r_v5_24 = bt.run(m_syn, p_std, PRE_START, METRICS_END)
    r_v4_24 = bt.run(m_syn, bt.make_preset_params("V4_STD"), PRE_START, METRICS_END)
    r_v3_24 = bt.run(m_syn, bt.make_preset_params("V3_STD"), PRE_START, METRICS_END)
    r_bh_24 = bt.buy_hold(m_syn, PRE_START, METRICS_END, weight=1.0)
    for title, rr, col, lw, ls in [
        (f"V5 2038-Std（24.8年累计 +{(r_v5_24.equity.iloc[-1]/1e6-1)*100:.1f}% / MDD {r_v5_24.maxdd()*100:.1f}% / Sh {r_v5_24.sharpe():.2f}）", r_v5_24, "#d97706", 2.6, "-"),
        (f"V4 2038-Std（24.8年累计 +{(r_v4_24.equity.iloc[-1]/1e6-1)*100:.1f}% / MDD {r_v4_24.maxdd()*100:.1f}%）", r_v4_24, "#9333ea", 1.6, "--"),
        (f"V3 2038-Std（24.8年累计 +{(r_v3_24.equity.iloc[-1]/1e6-1)*100:.1f}% / MDD {r_v3_24.maxdd()*100:.1f}%）", r_v3_24, "#0f766e", 1.3, ":"),
        (f"买入持有 100% 2038（24.8年累计 {(r_bh_24.equity.iloc[-1]/1e6-1)*100:.1f}% / MDD {r_bh_24.maxdd()*100:.1f}%）", r_bh_24, "#64748b", 1.35, "-"),
    ]:
        ax_top.plot(rr.equity.index, rr.equity.values / 1e4, label=title, color=col, linewidth=lw, linestyle=ls)
    ax_top.axvline(pd.Timestamp("2013-04-19"), color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.7)
    ax_top.text(pd.Timestamp("2013-07-01"), 680, "← 2002–2013 合成外推 (-6.8%/年展期拖累) | 2013–2026 100% 真实野村官方 NAV →",
                fontsize=8.6, fontweight="bold", color="#0f172a")
    for s_dt, e_dt, lbl_c, y_pos in [
        ("2008-07-01", "2008-12-30", "2008 GFC\n(-98%)", 13.0),
        ("2014-06-15", "2016-02-12", "2014 页岩崩", 1.4),
        ("2020-01-06", "2020-05-29", "2020 负油价", 1.4),
    ]:
        ax_top.axvspan(pd.Timestamp(s_dt), pd.Timestamp(e_dt), color="#fecaca", alpha=0.25)
        ax_top.text(pd.Timestamp(s_dt), y_pos, lbl_c, fontsize=7.8, color="#991b1b", fontweight="bold")
    ax_top.set_yscale("log")
    ax_top.set_yticks([1, 5, 20, 50, 100, 250, 650])
    ax_top.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_top.set_ylabel("税后净值（万円，对数）", fontsize=10, fontweight="bold")
    ax_top.set_title("24.8 年四大原油超级周期全程穿越（2002–2026）：V5 累计 +470% 再超 V4 (+436%) 与 V3 (+414%)", fontsize=11.8, fontweight="bold")
    ax_top.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="white")

    # Bottom panels: Real Scheme-A + Oil-2038 V5 Portfolio Synergy
    sa_eq = _load_scheme_a_equity(FULL_START, METRICS_END)
    if sa_eq is not None:
        c0, s0 = _blend_curve(sa_eq, res["OIL_STD"].equity, 0.0)
        c20_std, s20_std = _blend_curve(sa_eq, res["OIL_STD"].equity, 0.20)
        c20_agg, s20_agg = _blend_curve(sa_eq, res["OIL_AGG"].equity, 0.20)
        ax_bl.plot(c0.index, c0.values, color="#475569", linewidth=1.8, linestyle="--",
                   label=f"100% 方案A（年化 {s0['cagr']:+.2f}% / MDD {s0['mdd']:.1f}% / Sh {s0['sharpe']:.2f}）")
        ax_bl.plot(c20_std.index, c20_std.values, color="#d97706", linewidth=2.3,
                   label=f"80%方案A + 20% V5 Std（{s20_std['cagr']:+.2f}% / {s20_std['mdd']:.1f}% / Sh {s20_std['sharpe']:.2f}）")
        ax_bl.plot(c20_agg.index, c20_agg.values, color="#dc2626", linewidth=2.1,
                   label=f"80%方案A + 20% V5 Agg（{s20_agg['cagr']:+.2f}% / {s20_agg['mdd']:.1f}% / Sh {s20_agg['sharpe']:.2f}）")
        ax_bl.axvspan(pd.Timestamp("2022-01-04"), pd.Timestamp("2022-12-30"), color="#fef3c7", alpha=0.45)
        ax_bl.text(pd.Timestamp("2020-02-01"), 520, "2022 通胀熊\n方案A -6.8%\n+20%油 → +3.7%~+7.8%", fontsize=7.6, color="#92400e", fontweight="bold")
        ax_bl.set_yscale("log")
        ax_bl.set_yticks([100, 200, 300, 500, 800])
        ax_bl.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
        ax_bl.set_ylabel("组合净值（万円，起始 100 万）", fontsize=9.8, fontweight="bold")
        ax_bl.set_title(f"与 scheme-a-signal 真实组合协同（日相关仅 {s20_std['corr']:+.3f}）", fontsize=10.6, fontweight="bold")
        ax_bl.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white")

        ws = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
        f_std = [_blend_curve(sa_eq, res["OIL_STD"].equity, w)[1] for w in ws]
        f_agg = [_blend_curve(sa_eq, res["OIL_AGG"].equity, w)[1] for w in ws]
        ax_br.plot([abs(d["mdd"]) for d in f_std], [d["sharpe"] for d in f_std], marker="o", color="#d97706", linewidth=2.2, label="方案A + V5 2038-Std (50%上限)")
        ax_br.plot([abs(d["mdd"]) for d in f_agg], [d["sharpe"] for d in f_agg], marker="^", color="#dc2626", linewidth=2.2, label="方案A + V5 2038-Agg (70%上限)")
        for w, ds, da in zip(ws, f_std, f_agg):
            if w in (0.0, 0.15, 0.20, 0.30):
                ax_br.annotate(f"{int(w*100)}%", xy=(abs(ds["mdd"]), ds["sharpe"]), xytext=(abs(ds["mdd"]) - 0.12, ds["sharpe"] - 0.022),
                               fontsize=7.8, fontweight="bold", color="#92400e")
                if w > 0:
                    ax_br.annotate(f"{int(w*100)}%", xy=(abs(da["mdd"]), da["sharpe"]), xytext=(abs(da["mdd"]) + 0.15, da["sharpe"] + 0.012),
                                   fontsize=7.8, fontweight="bold", color="#b91c1c")
        ax_br.axhline(1.0, color="#059669", linestyle=":", linewidth=1.2)
        ax_br.text(28.9, 1.006, "Sharpe = 1.00 机构门槛", fontsize=7.8, color="#059669", fontweight="bold")
        ax_br.set_xlim(29.3, 20.9)
        ax_br.set_ylim(0.83, 1.18)
        ax_br.set_xlabel("组合最大回撤幅度 |MDD| (%)  ← 越靠右越稳健")
        ax_br.set_ylabel("组合年化夏普比率 (Sharpe)")
        ax_br.set_title("卫星仓位配比效率前沿（0% → 30% 原油卫星）", fontsize=10.6, fontweight="bold")
        ax_br.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")
    else:
        ax_bl.text(0.5, 0.5, "未检测到本地 scheme-a-signal 数据目录", ha="center", va="center")
        ax_br.text(0.5, 0.5, "运行 scheme-a-signal/research/fetch_data.py 后生成", ha="center", va="center")

    fig.savefig(CHART_DIR / "chart4_multicycle_and_synergy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated 4 V5 300-DPI charts in {CHART_DIR}")


if __name__ == "__main__":
    main()
