"""Systematic, anti-overfitting strategy study for single-asset 2038.T (Dubai Crude Oil 2x ETN).

Protocol (locked before inspecting OOS results):
  - Data: 100% real Nomura official 2038 daily redemption NAV (2013-04-19 .. 2026-12-24).
  - Full evaluable period: 2014-05-01 .. 2026-12-24 (12.65 years, after 252d warmup).
  - In-Sample (Design):    2014-05-01 .. 2020-12-30 (covers 2014-16 & 2020 oil collapses).
  - Out-of-Sample (Valid): 2021-01-04 .. 2026-12-24 (covers 2021-22 bull, 2022-25 chop/bear, 2026 surge).
  - Calendar-luck control: every candidate is averaged across all canonical rebalance offsets.
  - Japanese 特定口座（源泉徴収あり） 20.315% tax + 0.10% one-side friction.
"""
from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import backtest as bt  # noqa: E402

FULL_START = "2014-06-02"
IS_END = "2020-12-30"
OOS_START = "2021-01-04"
END = "2026-12-24"

_MKT: bt.Market | None = None


def _get_mkt() -> bt.Market:
    global _MKT
    if _MKT is None:
        _MKT = bt.load_market("nav")
    return _MKT


def offset_variants(p: bt.Params) -> list[bt.Params]:
    if p.rebalance_mode == "dual_slice":
        return [replace(p, tranche_days=(d, d + 10)) for d in range(1, 9)]
    if p.rebalance_mode == "monthly":
        return [replace(p, tranche_days=(d,)) for d in (1, 4, 7, 10, 13, 16)]
    return [replace(p, week_offset=w) for w in range(5)]


def eval_case(item: tuple[str, bt.Params]) -> tuple[str, dict, pd.Series]:
    name, p = item
    m = _get_mkt()
    variants = offset_variants(p)

    def span_stats(start: str, end: str | None) -> tuple[dict, pd.Series]:
        res_list = [bt.run(m, vp, start, end) for vp in variants]
        cagr = float(np.mean([r.cagr() for r in res_list]))
        mdd = float(np.mean([r.maxdd() for r in res_list]))
        worst_mdd = float(np.min([r.maxdd() for r in res_list]))
        sharpe = float(np.mean([r.sharpe() for r in res_list]))
        calmar = float(np.mean([r.calmar() for r in res_list]))
        exp = float(np.mean([r.exposure() for r in res_list]))
        trades = float(np.mean([r.trades_per_year() for r in res_list]))
        mean_ret = pd.concat([r.equity.pct_change().fillna(0.0) for r in res_list], axis=1).mean(axis=1)
        return {
            "cagr": cagr,
            "mdd": mdd,
            "worst_mdd": worst_mdd,
            "sharpe": sharpe,
            "calmar": calmar,
            "exp": exp,
            "trades": trades,
        }, mean_ret

    full, full_ret = span_stats(FULL_START, END)
    ins, _ = span_stats(FULL_START, IS_END)
    oos, _ = span_stats(OOS_START, END)

    # Also evaluate exact canonical offset (index 0, e.g., (1, 11) or Monday)
    r0 = bt.run(m, p, FULL_START, END)

    row = {
        "全期年化%": full["cagr"] * 100,
        "全期回撤%": full["mdd"] * 100,
        "全期夏普": full["sharpe"],
        "全期卡玛": full["calmar"],
        "选参年化%": ins["cagr"] * 100,
        "选参回撤%": ins["mdd"] * 100,
        "选参夏普": ins["sharpe"],
        "验证年化%": oos["cagr"] * 100,
        "验证回撤%": oos["mdd"] * 100,
        "验证夏普": oos["sharpe"],
        "均仓%": full["exp"] * 100,
        "笔/年": full["trades"],
        "基准日年化%": r0.cagr() * 100,
        "基准日回撤%": r0.maxdd() * 100,
    }
    return name, row, full_ret


def cscv_pbo(ret_df: pd.DataFrame, blocks: int = 10) -> float:
    """Probability of Backtest Overfitting (Bailey et al. CSCV)."""
    parts = np.array_split(ret_df.to_numpy(), blocks)
    s1 = np.array([x.sum(0) for x in parts])
    s2 = np.array([(x ** 2).sum(0) for x in parts])
    n = np.array([len(x) for x in parts])

    def sharpe(ix):
        ix = list(ix)
        k = n[ix].sum()
        mu = s1[ix].sum(0) / k
        var = np.maximum(s2[ix].sum(0) / k - mu ** 2, 1e-18)
        return mu / np.sqrt(var)

    below_median = []
    for ins in itertools.combinations(range(blocks), blocks // 2):
        out = [i for i in range(blocks) if i not in ins]
        best = int(np.argmax(sharpe(ins)))
        o = sharpe(out)
        below_median.append((o < o[best]).mean() < 0.5)
    return float(np.mean(below_median))


def build_candidates() -> dict[str, bt.Params]:
    cases: dict[str, bt.Params] = {}

    # 1. Direct translations of scheme-a-signal / CN- baseline (binary, no vol target)
    cases["基线·双切片 3/6/12M 定仓50%"] = bt.Params(
        signal_type="comp", horizons=(63, 126, 252), vol_target=None, max_weight=0.50, rebalance_mode="dual_slice"
    )
    cases["基线·双切片 3/6/12M 定仓100%"] = bt.Params(
        signal_type="comp", horizons=(63, 126, 252), vol_target=None, max_weight=1.00, rebalance_mode="dual_slice"
    )
    cases["基线·双切片 1/3/6M 定仓50%"] = bt.Params(
        signal_type="comp", horizons=(21, 63, 126), vol_target=None, max_weight=0.50, rebalance_mode="dual_slice"
    )
    cases["基线·双切片 1/3/6M 定仓100%"] = bt.Params(
        signal_type="comp", horizons=(21, 63, 126), vol_target=None, max_weight=1.00, rebalance_mode="dual_slice"
    )

    # 2. Systematic Signal x Sizing grid under dual_slice (1, 11)
    signals = {
        "comp(63/126/252)": dict(signal_type="comp", horizons=(63, 126, 252)),
        "comp(21/63/126)": dict(signal_type="comp", horizons=(21, 63, 126)),
        "comp(21/63/126/252)": dict(signal_type="comp", horizons=(21, 63, 126, 252)),
        "comp(42/84/126)": dict(signal_type="comp", horizons=(42, 84, 126)),
        "comp(63/126)": dict(signal_type="comp", horizons=(63, 126)),
        "comp(252)": dict(signal_type="comp", horizons=(252,)),
        "vote(21/63/126)": dict(signal_type="vote", horizons=(21, 63, 126)),
        "vote(21/63/126/252)": dict(signal_type="vote", horizons=(21, 63, 126, 252)),
        "vote(21/42/63/126)": dict(signal_type="vote", horizons=(21, 42, 63, 126)),
        "vote(42/84/168)": dict(signal_type="vote", horizons=(42, 84, 168)),
        "vote(63/126/252)": dict(signal_type="vote", horizons=(63, 126, 252)),
        "sma(50)": dict(signal_type="sma", ma_window=50),
        "sma(100)": dict(signal_type="sma", ma_window=100),
        "sma(150)": dict(signal_type="sma", ma_window=150),
        "sma(200)": dict(signal_type="sma", ma_window=200),
        "sma_vote(20/60/120)": dict(signal_type="sma_vote", ma_windows=(20, 60, 120)),
        "sma_vote(20/50/100/200)": dict(signal_type="sma_vote", ma_windows=(20, 50, 100, 200)),
        "sma_vote(50/100/200)": dict(signal_type="sma_vote", ma_windows=(50, 100, 200)),
        "comp_ma(21/63/126+100)": dict(signal_type="comp_ma", horizons=(21, 63, 126), ma_window=100),
        "comp_ma(63/126/252+100)": dict(signal_type="comp_ma", horizons=(63, 126, 252), ma_window=100),
    }

    # First compare all 20 signals under identical dual_slice + vol_target=25% (max 70%)
    for sname, skw in signals.items():
        cases[f"双切片·VT25·{sname}"] = bt.Params(
            vol_target=0.25, vol_windows=(20, 60), vol_floor=0.20, max_weight=0.70,
            rebalance_mode="dual_slice", **skw,
        )

    # 3. Compare rebalance frequencies on core canonical signals
    core_signals = {
        "vote(21/63/126)": dict(signal_type="vote", horizons=(21, 63, 126)),
        "vote(21/63/126/252)": dict(signal_type="vote", horizons=(21, 63, 126, 252)),
        "sma_vote(20/60/120)": dict(signal_type="sma_vote", ma_windows=(20, 60, 120)),
        "comp(21/63/126)": dict(signal_type="comp", horizons=(21, 63, 126)),
        "comp(63/126/252)": dict(signal_type="comp", horizons=(63, 126, 252)),
    }
    for mode_lbl, mode in [
        ("月度", "monthly"),
        ("周2切", "weekly_2slice"),
        ("周4切", "weekly_4slice"),
        ("周全", "weekly_full"),
    ]:
        for sname, skw in core_signals.items():
            cases[f"{mode_lbl}·VT25·{sname}"] = bt.Params(
                vol_target=0.25, vol_windows=(20, 60), vol_floor=0.20, max_weight=0.70,
                rebalance_mode=mode, **skw,
            )

    # 4. Compare Vol Target levels & Vol Windows & Max Weight on core dual_slice & weekly_2slice
    for mode_lbl, mode in [("双切片", "dual_slice"), ("周2切", "weekly_2slice")]:
        for sname in ("vote(21/63/126)", "sma_vote(20/60/120)", "comp(21/63/126)"):
            skw = core_signals[sname]
            for vt, mw in [(0.15, 0.50), (0.20, 0.60), (0.30, 0.80), (0.35, 1.00), (None, 0.50), (None, 0.70)]:
                vlbl = f"VT{int(vt*100)}" if vt else f"定仓{int(mw*100)}"
                cases[f"{mode_lbl}·{vlbl}·{sname}"] = bt.Params(
                    vol_target=vt, vol_windows=(20, 60), vol_floor=0.20, max_weight=mw,
                    rebalance_mode=mode, **skw,
                )

    # 5. Circuit breaker ablation on dual_slice + VT25
    for sname in ("vote(21/63/126)", "sma_vote(20/60/120)"):
        skw = core_signals[sname]
        for ds in (-0.15, -0.20, -0.25):
            cases[f"双切片·VT25·熔断10d{int(ds*100)}%·{sname}"] = bt.Params(
                vol_target=0.25, vol_windows=(20, 60), vol_floor=0.20, max_weight=0.70,
                rebalance_mode="dual_slice", daily_drop_stop=ds, daily_drop_window=10, **skw,
            )
        for vs in (1.00, 1.20):
            cases[f"双切片·VT25·高波熔断{int(vs*100)}%·{sname}"] = bt.Params(
                vol_target=0.25, vol_windows=(20, 60), vol_floor=0.20, max_weight=0.70,
                rebalance_mode="dual_slice", daily_vol_stop=vs, **skw,
            )

    return cases


def main() -> None:
    m = _get_mkt()
    print("=== 基准对照（税后，0.10% 单边摩擦，100% 真实野村官方 2038 偿还价额）===")
    for lbl, w in [("Buy&Hold 100% 2038", 1.0), ("Buy&Hold 50% 2038", 0.5), ("Buy&Hold 30% 2038", 0.3)]:
        rf = bt.buy_hold(m, FULL_START, END, weight=w)
        ri = bt.buy_hold(m, FULL_START, IS_END, weight=w)
        ro = bt.buy_hold(m, OOS_START, END, weight=w)
        print(
            f"  {lbl:20s} | 全期: {rf.cagr()*100:+6.2f}% / MDD {rf.maxdd()*100:6.1f}% / Sh {rf.sharpe():+.2f}"
            f" | 选参(14-20): {ri.cagr()*100:+6.2f}% / {ri.maxdd()*100:6.1f}%"
            f" | 验证(21-26): {ro.cagr()*100:+6.2f}% / {ro.maxdd()*100:6.1f}%"
        )

    cases = build_candidates()
    print(f"\n共评估 {len(cases)} 个候选方案（均取多组日历偏移平均）...")
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(eval_case, cases.items(), chunksize=4))

    table = pd.DataFrame({k: r for k, r, _ in out}).T
    ret_df = pd.concat({k: s for k, _, s in out}, axis=1)

    print("\n=== 一、20 种信号横评（统一：双切片 + VT25 + 上限70%）===")
    sig_rows = table[table.index.str.startswith("双切片·VT25·") & ~table.index.str.contains("熔断")]
    print(sig_rows.sort_values("选参夏普", ascending=False).round(2).to_string())

    print("\n=== 二、调仓频率对比（统一：VT25 + 上限70%）===")
    freq_mask = table.index.str.contains("VT25·(?:vote\\(21/63/126\\)|sma_vote\\(20/60/120\\)|comp\\(21/63/126\\))") & ~table.index.str.contains("熔断")
    print(table[freq_mask].sort_values(["选参夏普"], ascending=False).round(2).to_string())

    print("\n=== 三、按设计期（2014-2020）夏普排名前 15（不看验证期挑选，检验验证期表现）===")
    top_is = table.sort_values("选参夏普", ascending=False).head(15)
    print(top_is.round(2).to_string())

    print("\n=== 四、熔断消融对比 ===")
    cb_mask = table.index.str.contains("熔断") | table.index.isin(["双切片·VT25·vote(21/63/126)", "双切片·VT25·sma_vote(20/60/120)"])
    print(table[cb_mask].round(2).to_string())

    print("\n=== 五、样本内外一致性与过拟合检验 ===")
    corr_sh = table["选参夏普"].rank().corr(table["验证夏普"].rank())
    corr_cg = table["选参年化%"].rank().corr(table["验证年化%"].rank())
    pbo = cscv_pbo(ret_df, blocks=10)
    print(f"  全网格 {len(table)} 组 IS->OOS 排名相关: 夏普 {corr_sh:+.3f}, 年化 {corr_cg:+.3f}")
    print(f"  CSCV 过拟合概率 (PBO, 10 blocks): {pbo*100:.1f}%")
    out_csv = Path(__file__).parent / "study_results.csv"
    table.round(4).to_csv(out_csv)
    print(f"  已保存完整表格: {out_csv}")


if __name__ == "__main__":
    main()
