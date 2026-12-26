"""Generate 300 DPI Chinese backtest & red-team audit charts for Scheme 2038 V2 (Wave-3/Wave-5)."""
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
    res = {k: bt.run(m_nav, p, FULL_START, METRICS_END) for k, p in presets.items()}
    res["V1_STD"] = bt.run(m_nav, bt.make_preset_params("V1_STD"), FULL_START, METRICS_END)
    res["BH100"] = bt.buy_hold(m_nav, FULL_START, METRICS_END, weight=1.0)

    def lbl(title: str, r: bt.Result) -> str:
        return f"{title}（年化 {r.cagr()*100:+.2f}% / MDD {r.maxdd()*100:.1f}% / Sh {r.sharpe():.2f}）"

    # ==========================================================
    # Chart 1: 12.6-Year Equity Curve (Log) + Dynamic Drawdown
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.6), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)
    specs = [
        ("OIL_STD", "V2 2038-Std（均衡主推 · 50%上限）", "#d97706", 2.6, "-"),
        ("OIL_AGG", "V2 2038-Agg（进攻高波 · 70%上限）", "#dc2626", 2.0, "-"),
        ("OIL_SNIPER", "V2 2038-Sniper（双门控严选 · 60%上限）", "#059669", 1.9, "-."),
        ("OIL_WEEKLY", "V2 2038-W（极简周频 · 每周一检）", "#2563eb", 1.7, "--"),
        ("V1_STD", "参照：旧版 V1 (MAC10/30+Don20)", "#7c3aed", 1.4, ":"),
        ("BH100", "基准：买入持有 100% 2038.T", "#64748b", 1.5, "-"),
    ]
    for k, title, col, lw, ls in specs:
        r = res[k]
        s = r.equity / 1e4
        ax1.plot(s.index, s.values, label=lbl(title, r), color=col, linewidth=lw, linestyle=ls)
        dd = (s / s.cummax() - 1.0) * 100.0
        ax2.plot(dd.index, dd.values, color=col, linewidth=lw * 0.85, linestyle=ls)

    ax1.axvline(pd.Timestamp(OOS_START), color="#0f172a", linestyle="--", linewidth=1.2, alpha=0.65)
    ax1.text(pd.Timestamp("2021-02-15"), 680, "← 设计期 (2014–2020) | 样本外验证 (2021–2026) →", fontsize=9, fontweight="bold", color="#0f172a")
    ax1.set_yscale("log")
    ax1.set_ylabel("税后账户市值（万円，对数坐标，起始 100 万）", fontsize=10.5, fontweight="bold")
    ax1.set_title("方案 2038 V2「周期大3/大5浪模型」（日本特定口座 20.315% 税后）· 12.6 年全周期净值与回撤", fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(loc="lower left", fontsize=8.6, frameon=True, facecolor="white", framealpha=0.93)
    ax1.set_yticks([1, 5, 20, 50, 100, 200, 400, 700])
    ax1.get_yaxis().set_major_formatter(mticker.ScalarFormatter())

    crises = [
        ("2014-06-15", "2016-02-12", "2014-16 油崩\n(-96%)"),
        ("2018-10-04", "2018-12-28", "18Q4"),
        ("2020-01-06", "2020-05-29", "2020 负油价\n(-94%)"),
        ("2025-01-15", "2025-12-30", "2025 震荡熊\n(V2 空仓97%)"),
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
    # Chart 2: V2 OIL_STD Wave Exposure Timeline + Yearly Returns
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), gridspec_kw={"height_ratios": [1.15, 1]})
    r_std = res["OIL_STD"]
    w_pct = r_std.weights * 100.0
    ax1.fill_between(w_pct.index, 0, w_pct.values, color="#d97706", alpha=0.72, label="2038.T 实际仓位（仅在场 26.3% 天数）")
    ax1.fill_between(w_pct.index, w_pct.values, 100.0, color="#cbd5e1", alpha=0.45, label="日元现金防线（73.7% 天数满格空仓）")
    ax1.axhline(50, color="#92400e", linestyle="--", linewidth=1.0, alpha=0.8, label="50% 仓位硬顶")
    ax1.axvline(pd.Timestamp("2020-03-09"), color="#dc2626", linestyle=":", linewidth=1.3)
    ax1.annotate("2020-03-09 (-69.8%)\n提前空仓 0% 躲过", xy=(pd.Timestamp("2020-03-09"), 2),
                 xytext=(pd.Timestamp("2018-06-01"), 67), fontsize=8.6, fontweight="bold", color="#b91c1c",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax1.annotate("2025 震荡年\n全年仅出手 16 天 (+2.1%)", xy=(pd.Timestamp("2025-07-01"), 4),
                 xytext=(pd.Timestamp("2023-10-01"), 72), fontsize=8.6, fontweight="bold", color="#047857",
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("仓位比例 (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("方案 2038-Std（V2）历史大浪出击图谱：平时 74% 时间空仓，只在确认大3/大5浪时亮剑", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white")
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
    b_v1 = yr_rets(res["V1_STD"])
    b_bh = yr_rets(res["BH100"])
    ax2.bar(x - w_bar, b_std, width=w_bar, label="V2 2038-Std（大3/5浪主推 · 10/13正年）", color="#d97706")
    ax2.bar(x, b_v1, width=w_bar, label="旧版 V1（MAC+Don20 · 2025亏-26%）", color="#7c3aed", alpha=0.72)
    ax2.bar(x + w_bar, b_bh, width=w_bar, label="买入持有 100% 2038", color="#94a3b8")
    ax2.axhline(0, color="#0f172a", linewidth=0.9)
    for xi, v in zip(x - w_bar, b_std):
        ax2.text(xi, v + (3 if v >= 0 else -9), f"{v:+.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#92400e")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(y) for y in years])
    ax2.set_ylabel("自然年税后收益率 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("2014–2026 逐年税后收益对照：V2 10/13 正年，最差自然年仅 -2.8%（彻底根治 2025 震荡磨损）", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "chart2_exposure_and_annual.png", dpi=300)
    plt.close(fig)

    # ==========================================================
    # Chart 3: V2 Red-Team Audit Dashboard (Delay/Cost + Plateaus)
    # ==========================================================
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9))
    p_std = presets["OIL_STD"]
    m_open = bt.load_market("nav", gap_proxy=True)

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
        axes[0].text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v:+.2f}%", va="center", fontsize=8.3, fontweight="bold")
    axes[0].set_xlim(0, 15.2)
    axes[0].set_xlabel("全期税后年化收益率 (%)")
    axes[0].set_title("红队 A：V2 滑点摩擦与真晚 1~2 天抗压", fontsize=10.8, fontweight="bold")

    # Panel B: Engine A Higher-Low + Donchian Parameter Plateau (50% cap)
    hl_specs = [
        ("30/80\nD30", 30, 80, 30), ("40/100\nD30", 40, 100, 30), ("40/100\nD40", 40, 100, 40),
        ("40/120\nD40", 40, 120, 40), ("50/100\nD40", 50, 100, 40), ("60/120\nD40", 60, 120, 40),
        ("40/100\nD50", 40, 100, 50), ("40/100\nD60", 40, 100, 60),
    ]
    hl_is, hl_oos = [], []
    for _, rw, pw, en in hl_specs:
        pm = bt.Params(signal_type="wave_donchian", gate_type="hl", hl_recent=rw, hl_prior=pw,
                       enter_window=en, exit_window=10, climax_mult=1.35, climax_exit=5, max_weight=0.50)
        hl_is.append(bt.run(m_nav, pm, FULL_START, IS_END).cagr() * 100)
        hl_oos.append(bt.run(m_nav, pm, OOS_START, METRICS_END).cagr() * 100)
    xh = np.arange(len(hl_specs))
    axes[1].plot(xh, hl_is, marker="o", label="设计期 2014–2020 (IS)", color="#2563eb", linewidth=2)
    axes[1].plot(xh, hl_oos, marker="s", label="验证期 2021–2026 (OOS)", color="#dc2626", linewidth=2)
    axes[1].axhline(0, color="#64748b", linewidth=0.9)
    axes[1].axvline(2, color="#d97706", linestyle="--", linewidth=1.2, alpha=0.85)
    axes[1].set_xticks(xh)
    axes[1].set_xticklabels([s[0] for s in hl_specs], fontsize=7.8)
    axes[1].set_ylabel("税后年化 (%)")
    axes[1].set_title("红队 B：引擎 A 结构大浪高原（虚线=40/100·D40）", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.0)

    # Panel C: Engine B Macro SMA Gate + Wave-5 Climax Plateau
    ma_specs = [
        ("15>50\nD40", 15, 50, 1.35), ("20>60\nD30", 20, 60, 1.35), ("20>60\nD40", 20, 60, 1.35),
        ("20>60\nD50", 20, 60, 1.35), ("25>75\nD40", 25, 75, 1.35), ("30>90\nD40", 30, 90, 1.35),
        ("20>60\n无加速", 20, 60, None), ("20>60\nC1.40", 20, 60, 1.40),
    ]
    ma_is, ma_oos = [], []
    for lbl_s, sf, ss, cm in ma_specs:
        en = 30 if "D30" in lbl_s else (50 if "D50" in lbl_s else 40)
        pm = bt.Params(signal_type="wave_donchian", gate_type="sma_cross", gate_fast=sf, gate_slow=ss,
                       enter_window=en, exit_window=10, climax_mult=cm, climax_exit=5, max_weight=0.50)
        ma_is.append(bt.run(m_nav, pm, FULL_START, IS_END).cagr() * 100)
        ma_oos.append(bt.run(m_nav, pm, OOS_START, METRICS_END).cagr() * 100)
    xm = np.arange(len(ma_specs))
    axes[2].plot(xm, ma_is, marker="o", label="设计期 2014–2020 (IS)", color="#2563eb", linewidth=2)
    axes[2].plot(xm, ma_oos, marker="s", label="验证期 2021–2026 (OOS)", color="#dc2626", linewidth=2)
    axes[2].axhline(0, color="#64748b", linewidth=0.9)
    axes[2].axvline(2, color="#d97706", linestyle="--", linewidth=1.2, alpha=0.85)
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels([s[0] for s in ma_specs], fontsize=7.8)
    axes[2].set_ylabel("税后年化 (%)")
    axes[2].set_title("红队 C：引擎 B 周期均线 & 大5浪加速高原", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=8.0)

    fig.tight_layout()
    fig.savefig(CHART_DIR / "chart3_redteam_audit.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Generated 3 V2 charts in {CHART_DIR}")


if __name__ == "__main__":
    main()
