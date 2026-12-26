"""Generate 300 DPI Chinese backtest & red-team audit charts into reports/charts/."""
from __future__ import annotations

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
from redteam import FULL_START, IS_END, METRICS_END, OOS_START, PRESET_KEYS  # noqa: E402

CHART_DIR = ROOT / "reports" / "charts"

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFC"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.35
plt.rcParams["grid.linestyle"] = "--"


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    m_nav = bt.load_market("nav", gap_proxy=False)

    presets = {k: bt.make_preset_params(k) for k in PRESET_KEYS}
    bm_old = bt.Params(signal_type="comp", horizons=(63, 126, 252), max_weight=0.50, rebalance_mode="dual_slice")

    res = {k: bt.run(m_nav, p, FULL_START, METRICS_END) for k, p in presets.items()}
    res["BM_OLD"] = bt.run(m_nav, bm_old, FULL_START, METRICS_END)
    res["BH100"] = bt.buy_hold(m_nav, FULL_START, METRICS_END, weight=1.0)
    res["BH50"] = bt.buy_hold(m_nav, FULL_START, METRICS_END, weight=0.5)

    def lbl(title: str, r: bt.Result) -> str:
        return f"{title}（年化 {r.cagr()*100:+.2f}% / MDD {r.maxdd()*100:.1f}% / Sh {r.sharpe():.2f}）"

    # ==========================================================
    # Chart 1: 12.6-Year Equity Curve (Log) + Dynamic Drawdown
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.4), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)
    specs = [
        ("OIL_STD", "方案 2038-Std（均衡主推 · 50%上限）", "#d97706", 2.6, "-"),
        ("OIL_AGG", "方案 2038-Agg（进攻高波 · 70%上限）", "#dc2626", 2.0, "-"),
        ("OIL_WEEKLY", "方案 2038-W（周频极简 · 每周一检）", "#2563eb", 1.8, "--"),
        ("OIL_DUAL", "方案 2038-DS（双切片 · 每月1/11日）", "#059669", 1.8, "-."),
        ("BM_OLD", "对照：原版 3/6/12M 双切片(50%上限)", "#7c3aed", 1.4, ":"),
        ("BH100", "基准：买入持有 100% 2038.T", "#64748b", 1.5, "-"),
    ]
    for k, title, col, lw, ls in specs:
        r = res[k]
        s = r.equity / 1e4
        ax1.plot(s.index, s.values, label=lbl(title, r), color=col, linewidth=lw, linestyle=ls)
        dd = (s / s.cummax() - 1.0) * 100.0
        ax2.plot(dd.index, dd.values, color=col, linewidth=lw * 0.85, linestyle=ls)

    ax1.axvline(pd.Timestamp(OOS_START), color="#0f172a", linestyle="--", linewidth=1.2, alpha=0.65)
    ax1.text(pd.Timestamp("2021-02-15"), 520, "← 设计期 (2014–2020) | 样本外验证 (2021–2026) →", fontsize=9, fontweight="bold", color="#0f172a")
    ax1.set_yscale("log")
    ax1.set_ylabel("税后账户市值（万円，对数坐标，起始 100 万）", fontsize=10.5, fontweight="bold")
    ax1.set_title("方案 2038（NEXT NOTES 原油2倍 ETN · 日本特定口座 20.315% 税后）· 12.6 年全周期净值与回撤 (2014-06 ~ 2026-12)", fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.93)
    ax1.set_yticks([1, 5, 20, 50, 100, 200, 400, 600])
    ax1.get_yaxis().set_major_formatter(mticker.ScalarFormatter())

    crises = [
        ("2014-06-15", "2016-02-12", "2014-16 油价崩盘\n(-96%)"),
        ("2018-10-04", "2018-12-28", "18Q4"),
        ("2020-01-06", "2020-05-29", "2020 负油价\n(-94%)"),
        ("2025-01-15", "2025-12-30", "2025 震荡熊"),
    ]
    for s_dt, e_dt, txt in crises:
        for ax in (ax1, ax2):
            ax.axvspan(pd.Timestamp(s_dt), pd.Timestamp(e_dt), color="#cbd5e1", alpha=0.28)
        ax2.text(pd.Timestamp(s_dt), -95, txt, fontsize=8, color="#475569", ha="left", va="bottom")

    ax2.set_ylabel("动态回撤 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(-102, 4)
    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(CHART_DIR / "chart1_equity_and_drawdown.png", dpi=300)
    plt.close(fig)

    # ==========================================================
    # Chart 2: OIL_STD Exposure History + Yearly Returns Bars
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), gridspec_kw={"height_ratios": [1.15, 1]})
    r_std = res["OIL_STD"]
    w_pct = r_std.weights * 100.0
    ax1.fill_between(w_pct.index, 0, w_pct.values, color="#d97706", alpha=0.65, label="2038.T 实际仓位 (%)")
    ax1.fill_between(w_pct.index, w_pct.values, 100.0, color="#cbd5e1", alpha=0.45, label="日元现金防线 (%)")
    ax1.axhline(50, color="#92400e", linestyle="--", linewidth=1.0, alpha=0.8, label="50% 仓位硬顶")
    ax1.axvline(pd.Timestamp("2020-03-09"), color="#dc2626", linestyle=":", linewidth=1.3)
    ax1.annotate("2020-03-09 (-69.8%)\n提前空仓 0% 躲过", xy=(pd.Timestamp("2020-03-09"), 2),
                 xytext=(pd.Timestamp("2018-08-01"), 66), fontsize=8.8, fontweight="bold", color="#b91c1c",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("仓位比例 (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("方案 2038-Std 历史仓位动态演变（0% / 25% / 50% 三档阶梯 + ≥50% 永久现金防线）", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=9, frameon=True, facecolor="white")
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
    w_bar = 0.27
    b_std = yr_rets(res["OIL_STD"])
    b_ds = yr_rets(res["OIL_DUAL"])
    b_bh = yr_rets(res["BH100"])
    ax2.bar(x - w_bar, b_std, width=w_bar, label="2038-Std (主推)", color="#d97706")
    ax2.bar(x, b_ds, width=w_bar, label="2038-DS (双切片)", color="#059669")
    ax2.bar(x + w_bar, b_bh, width=w_bar, label="买入持有 100% 2038", color="#94a3b8")
    ax2.axhline(0, color="#0f172a", linewidth=0.9)
    for xi, v in zip(x - w_bar, b_std):
        ax2.text(xi, v + (3 if v >= 0 else -8), f"{v:+.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#92400e")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(y) for y in years])
    ax2.set_ylabel("自然年税后收益率 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("2014–2026 逐年税后收益对照（牛市吃肉，2014/2015/2018/2020 崩盘年全面防守）", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "chart2_exposure_and_annual.png", dpi=300)
    plt.close(fig)

    # ==========================================================
    # Chart 3: Red-Team Audit Dashboard (Delay / Cost / Parameter Plateau)
    # ==========================================================
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    p_std = presets["OIL_STD"]

    # Panel A: Friction & Delay resilience
    labels_a = ["0.01%成本", "0.05%成本", "0.10%基准", "0.20%成本", "0.30%成本", "0.50%极端", "T-Open跳空", "真晚1天", "真晚2天"]
    m_open = bt.load_market("nav", gap_proxy=True)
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
        axes[0].text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v:+.2f}%", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, 12.2)
    axes[0].set_xlabel("全期税后年化收益率 (%)")
    axes[0].set_title("红队 A：滑点摩擦与真实延迟抗压", fontsize=11, fontweight="bold")

    # Panel B: MAC Parameter Plateau (50% cap)
    mac_pairs = [(5, 15), (5, 20), (5, 25), (8, 24), (10, 25), (10, 30), (10, 40), (10, 50), (15, 45), (20, 60)]
    mac_is, mac_oos = [], []
    for f, s in mac_pairs:
        pm = bt.Params(signal_type="mac", fast_window=f, slow_window=s, max_weight=0.50, rebalance_mode="daily")
        mac_is.append(bt.run(m_nav, pm, FULL_START, IS_END).cagr() * 100)
        mac_oos.append(bt.run(m_nav, pm, OOS_START, METRICS_END).cagr() * 100)
    xm = np.arange(len(mac_pairs))
    axes[1].plot(xm, mac_is, marker="o", label="设计期 2014–2020 (IS)", color="#2563eb", linewidth=2)
    axes[1].plot(xm, mac_oos, marker="s", label="验证期 2021–2026 (OOS)", color="#dc2626", linewidth=2)
    axes[1].axhline(0, color="#64748b", linewidth=0.9)
    axes[1].axvline(5, color="#d97706", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels([f"{f}/{s}" for f, s in mac_pairs], rotation=40, fontsize=8)
    axes[1].set_ylabel("税后年化 (%)")
    axes[1].set_title("红队 B：MAC 均线参数高原（虚线=10/30）", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=8.2)

    # Panel C: Donchian Parameter Plateau (50% cap)
    don_pairs = [(15, 7), (20, 10), (25, 12), (30, 15), (40, 20), (50, 25), (60, 30)]
    don_is, don_oos = [], []
    for en, ex in don_pairs:
        pd_ = bt.Params(signal_type="donchian", enter_window=en, exit_window=ex, max_weight=0.50, rebalance_mode="daily")
        don_is.append(bt.run(m_nav, pd_, FULL_START, IS_END).cagr() * 100)
        don_oos.append(bt.run(m_nav, pd_, OOS_START, METRICS_END).cagr() * 100)
    xd = np.arange(len(don_pairs))
    axes[2].plot(xd, don_is, marker="o", label="设计期 2014–2020 (IS)", color="#2563eb", linewidth=2)
    axes[2].plot(xd, don_oos, marker="s", label="验证期 2021–2026 (OOS)", color="#dc2626", linewidth=2)
    axes[2].axhline(0, color="#64748b", linewidth=0.9)
    axes[2].axvline(1, color="#d97706", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[2].set_xticks(xd)
    axes[2].set_xticklabels([f"{en}/{ex}" for en, ex in don_pairs], rotation=35, fontsize=8.5)
    axes[2].set_ylabel("税后年化 (%)")
    axes[2].set_title("红队 C：Donchian 突破参数高原（虚线=20/10）", fontsize=11, fontweight="bold")
    axes[2].legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(CHART_DIR / "chart3_redteam_audit.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Generated 3 charts in {CHART_DIR}")


if __name__ == "__main__":
    main()
