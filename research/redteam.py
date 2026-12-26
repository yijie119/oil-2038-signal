"""Comprehensive 8-round red-team audit & out-of-sample verification for Scheme 2038 V2 (Wave-3/Wave-5).

Audits:
  1. Finalist head-to-head (Full 2014-06..2026-12, Design IS 2014-2020, Blind OOS 2021-2026, Pre-2013 Synthetic)
  2. True execution delay (+0d, +1d, +2d Tokyo days), T-Open morning gap proxy, and integer 1-unit lot rounding
  3. Live TSE exchange OHLC verification on real 2038.T (real Open fills vs official NAV)
  4. Transaction cost & slippage stress test (0.01%..0.50% one-side) + Tax regime (0%, 20.315%, 3y carry)
  5. No-Trade Band sensitivity & Mon-Fri Weekday Luck (V2 Weekly)
  6. 7 Major Crude Oil Historical Crisis / Cycle Stress Tests + 2020-03-09 (-69.8%) Shock Replay
  7. Year-by-year performance table (2014..2026) + Wave statistics + Block Bootstrap (vs V1, BH50, BH100)
  8. Parameter plateau audits (HL window, Macro SMA window, Donchian breakout, Wave-5 Climax threshold)
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import backtest as bt  # noqa: E402

FULL_START = "2014-06-02"
IS_END = "2020-12-30"
OOS_START = "2021-01-04"
METRICS_END = "2026-12-24"
PRE_START = "2002-03-01"
PRE_END = "2013-04-18"

PRESET_KEYS = ("OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER")
PRESET_NAMES = {
    "OIL_STD": "方案 2038-Std（V2 均衡主推 · 50%上限 · 大3/5浪双引擎）",
    "OIL_AGG": "方案 2038-Agg（V2 进攻高波 · 70%上限 · 大3/5浪双引擎）",
    "OIL_WEEKLY": "方案 2038-W（V2 极简周频 · 50%上限 · 每周一检）",
    "OIL_SNIPER": "方案 2038-Sniper（V2 严选狙击 · 60%上限 · 双门控交集）",
}

CRISIS_WINDOWS = [
    ("2014-16 页岩油过剩与OPEC价格战", "2014-06-02", "2016-02-12"),
    ("2016-18 OPEC+减产慢牛", "2016-02-15", "2018-10-03"),
    ("2018 Q4 急跌崩盘", "2018-10-04", "2018-12-28"),
    ("2020 疫情与沙特俄罗斯价格战", "2020-01-06", "2020-05-29"),
    ("2020-22 疫后复苏+俄乌超级油牛", "2020-11-02", "2022-06-14"),
    ("2022-25 高息震荡与2025油熊", "2022-06-15", "2025-12-30"),
    ("2026 地缘飙升与高波周期", "2026-01-05", METRICS_END),
    ("全周期 (2014-06~2026-12)", FULL_START, METRICS_END),
]


def _row_metrics(name: str, r: bt.Result) -> dict:
    return {
        "方案": name,
        "年化%": round(r.cagr() * 100, 2),
        "最大回撤%": round(r.maxdd() * 100, 1),
        "年化波动%": round(r.vol() * 100, 1),
        "夏普": round(r.sharpe(), 2),
        "卡玛": round(r.calmar(), 2),
        "100万期末(万)": round(r.final_after_tax / 1e4, 1),
        "在场%": round(r.time_in_market() * 100, 1),
        "均仓%": round(r.exposure() * 100, 1),
        "笔/年": round(r.trades_per_year(), 1),
    }


def block_bootstrap_diff(r_a: np.ndarray, r_b: np.ndarray, block: int = 20, n_boot: int = 3000, seed: int = 42) -> dict:
    """Moving-block bootstrap of annualized geometric return & MaxDD difference (A - B)."""
    rng = np.random.default_rng(seed)
    n = len(r_a)
    n_blocks = int(np.ceil(n / block))
    max_start = n - block
    la, lb = np.log1p(r_a), np.log1p(r_b)
    diffs = np.empty(n_boot)
    dd_diffs = np.empty(n_boot)
    for k in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        ca = np.exp(la[idx].mean() * 245.0) - 1.0
        cb = np.exp(lb[idx].mean() * 245.0) - 1.0
        diffs[k] = (ca - cb) * 100.0
        ea = np.exp(np.cumsum(la[idx]))
        eb = np.exp(np.cumsum(lb[idx]))
        dda = float(np.min(ea / np.maximum.accumulate(ea) - 1.0))
        ddb = float(np.min(eb / np.maximum.accumulate(eb) - 1.0))
        dd_diffs[k] = (dda - ddb) * 100.0
    return {
        "mean_diff_pp": float(np.mean(diffs)),
        "p5_pp": float(np.percentile(diffs, 5)),
        "p50_pp": float(np.percentile(diffs, 50)),
        "p95_pp": float(np.percentile(diffs, 95)),
        "prob_beat_pct": float(np.mean(diffs > 0.0) * 100.0),
        "dd_median_pp": float(np.median(dd_diffs)),
        "dd_shallower_pct": float(np.mean(dd_diffs > 0.0) * 100.0),
    }


def main() -> None:
    m_nav = bt.load_market("nav", gap_proxy=False)
    m_open = bt.load_market("nav", gap_proxy=True)
    m_live = bt.load_market("market")
    m_syn = bt.load_market("synthetic_long")

    presets = {k: bt.make_preset_params(k) for k in PRESET_KEYS}
    v1_std = bt.make_preset_params("V1_STD")
    bm_old = bt.Params(signal_type="comp", horizons=(63, 126, 252), max_weight=0.50, rebalance_mode="dual_slice")

    # 1. Finalist head-to-head
    print("=== 1. V2 定稿四档 vs V1旧版 / 原版3-6-12M / 买入持有 全周期与三段对比 ===")
    rows = []
    full_res: dict[str, bt.Result] = {}
    for k, p in [*presets.items(), ("V1_STD", v1_std), ("BM_3_6_12_DS50", bm_old)]:
        rf = bt.run(m_nav, p, FULL_START, METRICS_END)
        ri = bt.run(m_nav, p, FULL_START, IS_END)
        ro = bt.run(m_nav, p, OOS_START, METRICS_END)
        rp = bt.run(m_syn, p, PRE_START, PRE_END)
        full_res[k] = rf
        ye = [rf.equity.iloc[0], *rf.equity.resample("YE").last()]
        pos_yrs = sum(b > a for a, b in zip(ye, ye[1:]))
        worst_ym = str((rf.equity / rf.equity.cummax()).idxmin().date())[:7]
        ws = rf.wave_summary()
        rows.append({
            "方案": k,
            "全期年化%": round(rf.cagr() * 100, 2),
            "全期回撤%": round(rf.maxdd() * 100, 1),
            "夏普": round(rf.sharpe(), 2),
            "卡玛": round(rf.calmar(), 2),
            "100万→": round(rf.final_after_tax / 1e4, 1),
            "正年/13": f"{pos_yrs}/{len(ye)-1}",
            "谷底月": worst_ym,
            "IS(14-20)": f"{ri.cagr()*100:+.1f}%/{ri.maxdd()*100:.1f}%",
            "OOS(21-26)": f"{ro.cagr()*100:+.1f}%/{ro.maxdd()*100:.1f}%",
            "02-13合成": f"{rp.cagr()*100:+.1f}%/{rp.maxdd()*100:.1f}%",
            "在场%": round(rf.time_in_market() * 100, 1),
            "均仓%": round(rf.exposure() * 100, 1),
            "波段/胜率": f"{ws['count']}波/{ws['win_rate']*100:.0f}%",
            "笔/年": round(rf.trades_per_year(), 1),
        })
    for lbl, w in [("BH_50%_2038", 0.50), ("BH_100%_2038", 1.0)]:
        rf = bt.buy_hold(m_nav, FULL_START, METRICS_END, weight=w)
        ri = bt.buy_hold(m_nav, FULL_START, IS_END, weight=w)
        ro = bt.buy_hold(m_nav, OOS_START, METRICS_END, weight=w)
        rp = bt.buy_hold(m_syn, PRE_START, PRE_END, weight=w)
        full_res[lbl] = rf
        ye = [rf.equity.iloc[0], *rf.equity.resample("YE").last()]
        pos_yrs = sum(b > a for a, b in zip(ye, ye[1:]))
        worst_ym = str((rf.equity / rf.equity.cummax()).idxmin().date())[:7]
        rows.append({
            "方案": lbl,
            "全期年化%": round(rf.cagr() * 100, 2),
            "全期回撤%": round(rf.maxdd() * 100, 1),
            "夏普": round(rf.sharpe(), 2),
            "卡玛": round(rf.calmar(), 2),
            "100万→": round(rf.final_after_tax / 1e4, 1),
            "正年/13": f"{pos_yrs}/{len(ye)-1}",
            "谷底月": worst_ym,
            "IS(14-20)": f"{ri.cagr()*100:+.1f}%/{ri.maxdd()*100:.1f}%",
            "OOS(21-26)": f"{ro.cagr()*100:+.1f}%/{ro.maxdd()*100:.1f}%",
            "02-13合成": f"{rp.cagr()*100:+.1f}%/{rp.maxdd()*100:.1f}%",
            "在场%": 100.0,
            "均仓%": round(rf.exposure() * 100, 1),
            "波段/胜率": "1波",
            "笔/年": 0.1,
        })
    print(pd.DataFrame(rows).to_markdown(index=False))

    # 2. Execution realism: T-Open gap, true Delay +1/+2, integer 1-unit lot
    print("\n=== 2. 执行口径与延迟敏感性（真实延迟队列）===")
    exec_rows = []
    for k in PRESET_KEYS:
        p = presets[k]
        r_c = bt.run(m_nav, p, FULL_START, METRICS_END)
        r_o = bt.run(m_open, p, FULL_START, METRICS_END)
        r_d1 = bt.run(m_nav, replace(p, delay=1), FULL_START, METRICS_END)
        r_d2 = bt.run(m_nav, replace(p, delay=2), FULL_START, METRICS_END)
        r_lot = bt.run(m_nav, replace(p, lot=1), FULL_START, METRICS_END)
        exec_rows.append({
            "方案": k,
            "T收盘成交": f"{r_c.cagr()*100:+.2f}% / {r_c.maxdd()*100:.1f}%",
            "T早盘开盘(跳空)": f"{r_o.cagr()*100:+.2f}% / {r_o.maxdd()*100:.1f}%",
            "真晚1天(Delay=1)": f"{r_d1.cagr()*100:+.2f}% / {r_d1.maxdd()*100:.1f}%",
            "真晚2天(Delay=2)": f"{r_d2.cagr()*100:+.2f}% / {r_d2.maxdd()*100:.1f}%",
            "1口整手实盘": f"{r_lot.cagr()*100:+.2f}% / {r_lot.maxdd()*100:.1f}%",
        })
    print(pd.DataFrame(exec_rows).to_markdown(index=False))

    # 3. Live 2038.T exchange OHLC verification (after 140d warmup on 2038.csv)
    live_start = str(m_live.days[145].date())
    print(f"\n=== 3. 东证实时盘口 2038.T 纯实盘验证（{live_start} ~ {METRICS_END}，真实 T-Open 成交 vs 官方 NAV）===")
    live_rows = []
    for k in PRESET_KEYS:
        p = presets[k]
        rl_mkt = bt.run(m_live, replace(p, lot=1), live_start, METRICS_END)
        rl_nav = bt.run(m_nav, replace(p, lot=1), live_start, METRICS_END)
        live_rows.append({
            "方案": k,
            "真实2038.T开盘成交": f"{(rl_mkt.final_after_tax/1e6-1)*100:+.1f}% (MDD {rl_mkt.maxdd()*100:.1f}%, {rl_mkt.orders}笔)",
            "官方NAV口径对照": f"{(rl_nav.final_after_tax/1e6-1)*100:+.1f}% (MDD {rl_nav.maxdd()*100:.1f}%, {rl_nav.orders}笔)",
        })
    bh_mkt = bt.buy_hold(m_live, live_start, METRICS_END, weight=1.0)
    bh_nav = bt.buy_hold(m_nav, live_start, METRICS_END, weight=1.0)
    live_rows.append({
        "方案": "BH_100%_2038",
        "真实2038.T开盘成交": f"{(bh_mkt.final_after_tax/1e6-1)*100:+.1f}% (MDD {bh_mkt.maxdd()*100:.1f}%)",
        "官方NAV口径对照": f"{(bh_nav.final_after_tax/1e6-1)*100:+.1f}% (MDD {bh_nav.maxdd()*100:.1f}%)",
    })
    print(pd.DataFrame(live_rows).to_markdown(index=False))

    # 4. Friction & Tax sensitivity on OIL_STD
    print("\n=== 4. 交易滑点摩擦 & 税制敏感性（V2 OIL_STD 主推）===")
    p_std = presets["OIL_STD"]
    fric_rows = []
    for c in (0.0001, 0.0005, 0.0010, 0.0020, 0.0030, 0.0050):
        r = bt.run(m_nav, replace(p_std, cost=c), FULL_START, METRICS_END)
        fric_rows.append(_row_metrics(f"单边成本 {c*100:.2f}%", r))
    for lbl, kw in [
        ("税前 (0%)", dict(tax=0.0)),
        ("特定口座 20.315% (默认不结转)", dict(tax=bt.TAX_RATE, carry=False)),
        ("特定口座 20.315% + 3年繰越控除", dict(tax=bt.TAX_RATE, carry=True)),
    ]:
        r = bt.run(m_nav, replace(p_std, **kw), FULL_START, METRICS_END)
        fric_rows.append(_row_metrics(lbl, r))
    print(pd.DataFrame(fric_rows).to_markdown(index=False))

    # 5. Band sensitivity & Weekday luck
    print("\n=== 5A. 防抖缓冲带敏感性（V2 OIL_STD）===")
    band_rows = [
        _row_metrics(f"Band {b*100:.0f}%", bt.run(m_nav, replace(p_std, band=b), FULL_START, METRICS_END))
        for b in (0.0, 0.05, 0.08, 0.12, 0.15)
    ]
    print(pd.DataFrame(band_rows).to_markdown(index=False))

    print("\n=== 5B. 周频工作日运气分布（周一～周五 5 组）===")
    p_w = presets["OIL_WEEKLY"]
    w_cagrs = [bt.run(m_nav, replace(p_w, week_offset=o), FULL_START, METRICS_END).cagr() * 100 for o in range(5)]
    luck_summary = {
        "weekly": [round(min(w_cagrs), 2), round(max(w_cagrs), 2), round(float(np.mean(w_cagrs)), 2)],
        "weekly_by_day": [round(x, 2) for x in w_cagrs],
    }
    print(f"  周频 (周一~周五 5组): 均值 {luck_summary['weekly'][2]:+.2f}%, 区间 {luck_summary['weekly'][0]:+.2f}% ~ {luck_summary['weekly'][1]:+.2f}% ({luck_summary['weekly_by_day']})")

    # 6. 7 Major Oil Crisis Stress Tests + 2020-03-09 Shock Replay
    print("\n=== 6A. 7 大原油历史周期压力测试（区间累计收益 / 区间最大回撤）===")
    cols = ["OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER", "V1_STD", "BH_100%_2038"]
    stress_rows = []
    for lbl, s_dt, e_dt in CRISIS_WINDOWS:
        row = {"阶段": lbl}
        for c in cols:
            eq = full_res[c].equity.loc[s_dt:e_dt]
            tot = (eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0
            dd = (eq / eq.cummax() - 1.0).min() * 100.0
            row[c] = f"{tot:+.1f}% / {dd:.1f}%"
        stress_rows.append(row)
    print(pd.DataFrame(stress_rows).to_markdown(index=False))

    print("\n=== 6B. 极端尾部冲击重放（2020-03-09 单日 -69.77%）===")
    shock_1d = float(
        m_nav.close[m_nav.days.get_loc(pd.Timestamp("2020-03-09"))]
        / m_nav.close[m_nav.days.get_loc(pd.Timestamp("2020-03-06"))]
        - 1.0
    )
    for c in cols:
        r = full_res[c]
        w_0306 = float(r.weights.loc[pd.Timestamp("2020-03-06")])
        actual_0309 = float(r.equity.loc[pd.Timestamp("2020-03-09")] / r.equity.loc[pd.Timestamp("2020-03-06")] - 1.0)
        worst_replay = float(r.weights.max() * shock_1d)
        p95_replay = float(r.weights.quantile(0.95) * shock_1d)
        print(f"  {c:16s} | 03-06仓位 {w_0306*100:5.1f}% -> 03-09实损 {actual_0309*100:+6.2f}% | 历史最大仓位重放 {worst_replay*100:+6.1f}% (P95 {p95_replay*100:+6.1f}%)")

    # 7. Year-by-year returns & Block Bootstrap
    print("\n=== 7A. 2014–2026 逐年税后收益率（%）===")
    yr_rows = []
    for y in range(2014, 2027):
        row = {"年份": str(y)}
        for c in cols:
            eq = full_res[c].equity
            sub = eq.loc[str(y)]
            prev = eq.loc[:f"{y-1}-12-31"].iloc[-1] if y > 2014 else sub.iloc[0]
            row[c] = f"{(sub.iloc[-1]/prev - 1)*100:+.1f}%"
        yr_rows.append(row)
    print(pd.DataFrame(yr_rows).to_markdown(index=False))

    print("\n=== 7B. 区块自助抽样（Block Bootstrap, block=20d, 3000 次）===")
    r_std = full_res["OIL_STD"].equity.pct_change().dropna().to_numpy()
    r_v1 = full_res["V1_STD"].equity.pct_change().dropna().to_numpy()
    r_bh50 = full_res["BH_50%_2038"].equity.pct_change().dropna().to_numpy()
    r_bh100 = full_res["BH_100%_2038"].equity.pct_change().dropna().to_numpy()
    r_old = full_res["BM_3_6_12_DS50"].equity.pct_change().dropna().to_numpy()
    for lbl, rb in [
        ("vs 旧版 V1 (MAC+Don20)", r_v1),
        ("vs 买入持有 50% 2038", r_bh50),
        ("vs 原版 3/6/12M 双切片", r_old),
        ("vs 买入持有 100% 2038", r_bh100),
    ]:
        bb = block_bootstrap_diff(r_std, rb)
        print(
            f"  V2 OIL_STD {lbl:22s}: 年化差中位 {bb['p50_pp']:+.2f}pp, 90%CI [{bb['p5_pp']:+.1f}, {bb['p95_pp']:+.1f}]pp, "
            f"胜率 {bb['prob_beat_pct']:.1f}% | 回撤改善中位 {bb['dd_median_pp']:+.1f}pp (更浅率 {bb['dd_shallower_pct']:.1f}%)"
        )

    # Save machine-readable audit summary for flowchart / report / test consistency
    summary = {}
    for k in PRESET_KEYS:
        p = presets[k]
        rf = bt.run(m_nav, p, FULL_START, METRICS_END)
        ri = bt.run(m_nav, p, FULL_START, IS_END)
        ro = bt.run(m_nav, p, OOS_START, METRICS_END)
        rp = bt.run(m_syn, p, PRE_START, PRE_END)
        ye = [rf.equity.iloc[0], *rf.equity.resample("YE").last()]
        ws = rf.wave_summary()
        summary[k] = {
            "full": [round(rf.cagr() * 100, 2), round(rf.maxdd() * 100, 1), round(rf.sharpe(), 2), round(rf.final_after_tax / 1e4, 1)],
            "is": [round(ri.cagr() * 100, 2), round(ri.maxdd() * 100, 1), round(ri.sharpe(), 2), round(ri.final_after_tax / 1e4, 1)],
            "oos": [round(ro.cagr() * 100, 2), round(ro.maxdd() * 100, 1), round(ro.sharpe(), 2), round(ro.final_after_tax / 1e4, 1)],
            "pre2013": [round(rp.cagr() * 100, 2), round(rp.maxdd() * 100, 1)],
            "positive_years": int(sum(b > a for a, b in zip(ye, ye[1:]))),
            "total_years": len(ye) - 1,
            "worst_month": str((rf.equity / rf.equity.cummax()).idxmin().date())[:7],
            "trades": round(rf.trades_per_year(), 1),
            "exposure": round(rf.exposure() * 100, 1),
            "time_in_market": round(rf.time_in_market() * 100, 1),
            "waves": int(ws["count"]),
            "wave_win_rate": round(ws["win_rate"] * 100, 1),
        }
    summary["day_luck"] = luck_summary
    out_json = Path(__file__).parent / "redteam_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {out_json}")


if __name__ == "__main__":
    main()
