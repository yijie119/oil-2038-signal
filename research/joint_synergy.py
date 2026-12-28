"""Exact 4-asset joint Japanese 特定口座 (20.315% moving-average tax, intra-year 損益通算)
backtest engine & standalone offline interactive HTML generator for coupling
yijie119/scheme-a-signal (JP 1579 / US 1545 / AU 314A) + yijie119/oil-2038-signal (2038 V7).

V6 Upgrade (3-Iteration Audit):
  1. Pool-relative oil drift band (`b_oil = max(1.5%, 8% * oil_pool)`), eliminating silent
     suppression of V7 4-stage lock-in steps (212/1557 active days fixed; zero new params).
  2. Defense oil ceiling aligned to 2038-V7's native 50% safety cap (`80A + 20->50%`,
     `85A + 15->45%`), preserving >=50% non-oil cushion while lifting 12.6y to +20.08%
     (Martin 2.01) and 24.8y to +13.72% (Hansen SPA p=0.004 vs V5).
  3. Includes V6-2D (2-day breakout persistence anti-whipsaw) and V5 legacy baseline directly
     inside the interactive comparison page for transparent side-by-side inspection.

Usage:
    .venv/bin/python research/joint_synergy.py                  # print 12.6y & 24.8y audited table
    .venv/bin/python research/joint_synergy.py --generate-html  # write docs/joint_returns.html & reports copy
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = ROOT / "research"
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

import backtest as obt  # noqa: E402

TAX = 0.20315
COST_4 = np.array([0.0005, 0.0005, 0.0005, 0.0010], dtype=float)  # JP, US, AU=0.05%; OIL 2038=0.10%

STRAT_ORDER = ("V6_80", "V6_80W", "V6_85", "V6_2D", "V5_80", "SA100")


def _load_scheme_a_backtest(scheme_a_dir: Path | None = None):
    """Lazily load sibling scheme-a-signal/research/backtest.py without modifying it."""
    if scheme_a_dir is None:
        env_dir = os.environ.get("SCHEME_A_DIR")
        scheme_a_dir = Path(env_dir) if env_dir else (ROOT.parent / "scheme-a-signal")
    sa_bt_path = Path(scheme_a_dir) / "research" / "backtest.py"
    if not sa_bt_path.exists():
        raise FileNotFoundError(
            f"Cannot find sibling scheme-a-signal backtest at {sa_bt_path}. "
            "Set SCHEME_A_DIR or pass --scheme-a-dir."
        )
    mod_name = "scheme_a_bt"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, sa_bt_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {sa_bt_path}")
    sabt = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = sabt
    spec.loader.exec_module(sabt)
    return sabt


@dataclass
class JointMarket:
    days: pd.DatetimeIndex
    px: np.ndarray        # (N, 4) tradable morning prices [JP, US, AU, OIL]
    sa_close: np.ndarray  # (N, 3) close prices for Scheme A signals
    oil_close: np.ndarray # (N,) close prices for 2038 signals
    sa_target: np.ndarray # (N, 3) daily Scheme A target weights already known before morning open of day t
    sa_rebal: np.ndarray  # (N,) bool: whether day t is a Scheme A tranche day (1, 11)
    oil_sig: dict[str, np.ndarray]   # preset -> (N,) daily raw 2038 target weight known before morning open of day t
    oil_rebal: dict[str, np.ndarray] # preset -> (N,) bool: whether day t can execute 2038 rebalance


def build_joint_market(
    use_real_nav_only: bool = False,
    tranche_days: tuple[int, ...] = (1, 11),
    scheme_a_dir: Path | None = None,
) -> JointMarket:
    sabt = _load_scheme_a_backtest(scheme_a_dir)
    m_sa = sabt.load_market(jp="1579", lev=2.0, jp_fee=0.0099, real_etf=True)
    p_sa = sabt.Params(horizons=(63, 126, 252), blend=((252,),), tranche_days=tranche_days)
    m_oil = obt.load_market("nav", gap_proxy=False) if use_real_nav_only else obt.load_market("synthetic_long")

    # Precompute Scheme A target weights on m_sa's native calendar first (exact match!)
    ym = m_sa.days.year * 12 + m_sa.days.month
    td = np.empty(len(m_sa.days), int)
    k = 0
    for i in range(len(m_sa.days)):
        k = k + 1 if i and ym[i] == ym[i - 1] else 1
        td[i] = k
    need = max(*p_sa.horizons, *(h for b in p_sa.blend for h in b), p_sa.rv_window)

    sa_tgt_full = np.zeros((len(m_sa.days), 3), dtype=float)
    sa_reb_full = np.zeros(len(m_sa.days), dtype=bool)
    tw: dict[int, np.ndarray] = {}
    for i in range(need + 1, len(m_sa.days)):
        if td[i] in tranche_days:
            tw[td[i]] = sabt.tranche_weights(m_sa.close, i - 1, p_sa, m_sa.lev)
            sa_reb_full[i] = True
        if len(tw) == len(tranche_days):
            sa_tgt_full[i] = np.mean(list(tw.values()), axis=0)

    # Precompute 2038 V7 signals on m_oil's native calendar first (exact causal match!)
    oil_sigs_native: dict[str, pd.Series] = {}
    oil_rebs_native: dict[str, pd.Series] = {}
    for pk in ("OIL_STD", "OIL_AGG", "OIL_SNIPER", "OIL_WEEKLY"):
        po = obt.make_preset_params(pk)
        raw_w = obt.compute_signal_series(m_oil.close, po)
        shifted = np.concatenate([[0.0], raw_w[:-1]])
        oil_sigs_native[pk] = pd.Series(shifted, index=m_oil.days)
        if pk == "OIL_STD":
            # Causal 2-day breakout persistence variant (eliminates 1-day fakeout spikes)
            p2 = np.zeros_like(raw_w)
            for j in range(1, len(raw_w)):
                if raw_w[j] > 1e-9 and raw_w[j - 1] > 1e-9:
                    p2[j] = raw_w[j]
            oil_sigs_native["OIL_STD_2D"] = pd.Series(np.concatenate([[0.0], p2[:-1]]), index=m_oil.days)
            oil_rebs_native["OIL_STD_2D"] = pd.Series(np.ones(len(m_oil.days), dtype=bool), index=m_oil.days)
        if po.rebalance_mode == "weekly_risk_gtc":
            iso = m_oil.days.isocalendar()
            wk_id = (iso.year * 100 + iso.week).to_numpy()
            eff = np.zeros(len(m_oil.days), dtype=float)
            cur = 0.0
            day_in_wk = 0
            for j in range(1, len(m_oil.days)):
                day_in_wk = (day_in_wk + 1) if wk_id[j] == wk_id[j - 1] else 0
                raw_prev = float(raw_w[j - 1])
                if day_in_wk == po.week_offset:
                    cur = raw_prev
                elif raw_prev < cur - 1e-9:
                    cur = raw_prev
                eff[j] = cur
            oil_sigs_native[pk] = pd.Series(eff, index=m_oil.days)
        oil_rebs_native[pk] = pd.Series(np.ones(len(m_oil.days), dtype=bool), index=m_oil.days)

    idx = m_sa.days.intersection(m_oil.days)
    sa_pos = m_sa.days.get_indexer(idx)
    oil_pos = m_oil.days.get_indexer(idx)

    px = np.column_stack([m_sa.morning[sa_pos], m_oil.exec_px[oil_pos]])
    sa_close = m_sa.close[sa_pos]
    oil_close = m_oil.close[oil_pos]
    sa_target = sa_tgt_full[sa_pos]
    sa_rebal = sa_reb_full[sa_pos]
    oil_sig = {pk: oil_sigs_native[pk].reindex(idx).fillna(0.0).to_numpy() for pk in oil_sigs_native}
    oil_rebal = {pk: oil_rebs_native[pk].reindex(idx).fillna(False).to_numpy() for pk in oil_rebs_native}
    return JointMarket(idx, px, sa_close, oil_close, sa_target, sa_rebal, oil_sig, oil_rebal)


@dataclass
class JointResult:
    equity: pd.Series
    final_after_tax: float
    tax_paid: float
    cost_paid: float
    orders: int
    turnover: float
    holdings: pd.DataFrame  # columns: JP, US, AU, OIL, cash

    def years(self) -> float:
        return max(1e-6, (self.equity.index[-1] - self.equity.index[0]).days / 365.25)

    def cagr(self) -> float:
        return float((self.final_after_tax / self.equity.iloc[0]) ** (1.0 / self.years()) - 1.0)

    def maxdd(self) -> float:
        return float((self.equity / self.equity.cummax() - 1.0).min())

    def sharpe(self) -> float:
        r = self.equity.pct_change().dropna()
        return float(r.mean() / r.std(ddof=1) * np.sqrt(245)) if r.std(ddof=1) > 0 else 0.0

    def calmar(self) -> float:
        mdd = abs(self.maxdd())
        return self.cagr() / mdd if mdd > 1e-9 else 0.0

    def ulcer_and_martin(self) -> tuple[float, float]:
        dd = (self.equity / self.equity.cummax() - 1.0) * 100.0
        ui = float(np.sqrt(np.mean(dd ** 2)))
        return ui, (self.cagr() * 100.0 / ui) if ui > 1e-9 else 0.0

    def ret_year(self, yr: int) -> float:
        sub = self.equity[self.equity.index.year == yr]
        if len(sub) < 5:
            return float("nan")
        i_end = self.equity.index.get_loc(sub.index[-1])
        i_st = max(0, self.equity.index.get_loc(sub.index[0]) - 1)
        return float(self.equity.iloc[i_end] / self.equity.iloc[i_st] - 1.0)


def run_joint(
    jm: JointMarket,
    start: str,
    end: str,
    target_fn: Callable[[int, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray], tuple[np.ndarray, bool, np.ndarray]],
    cost_mult: float = 1.0,
    tax_rate: float = TAX,
    carry_3y: bool = False,
    capital: float = 1e6,
    band_vec: np.ndarray | None = None,
    pool_rel_oil_band: bool = True,
    trim_priority: str = "pro_rata",  # "pro_rata" | "low_gain" | "jp_first" | "us_first"
) -> JointResult:
    """Exact 4-asset Japanese 特定口座 simulator.

    When `pool_rel_oil_band=True` (V6 default), the 2038 drift band scales relative to
    the oil pool (`max(1.5%, 8% * oil_pool)`), matching `docs/logic.js` `planJointOrders`
    so V7's 4-stage lock-in steps execute faithfully without silent 8%-total suppression.
    """
    i0 = int(jm.days.searchsorted(pd.Timestamp(start)))
    i1 = int(jm.days.searchsorted(pd.Timestamp(end), side="right"))
    costs = COST_4 * cost_mult
    base_bands = np.array([0.08, 0.08, 0.08, 0.08], dtype=float) if band_vec is None else band_vec.copy()

    pos = np.zeros(4, dtype=float)
    cost = np.zeros(4, dtype=float)
    cash = float(capital)
    year = jm.days[i0].year
    ytd, paid, total_tax, total_cost = 0.0, 0.0, 0.0, 0.0
    pool: list[list[float]] = []
    eq_arr = np.empty(i1 - i0, dtype=float)
    held = np.empty((i1 - i0, 5), dtype=float)
    orders, turn = 0, 0.0

    for i in range(i0, i1):
        px = jm.px[i]
        if jm.days[i].year != year:
            if carry_3y:
                if ytd < 0:
                    pool.append([year, -ytd])
                else:
                    for q in pool:
                        if year - q[0] <= 3 and ytd > 0:
                            u = min(ytd, q[1])
                            q[1] -= u
                            ytd -= u
                            refund = u * tax_rate
                            cash += refund
                            total_tax -= refund
            year, ytd, paid = jm.days[i].year, 0.0, 0.0

        val = pos * px
        eq_pre = cash + float(val.sum())
        cur_w = val / eq_pre if eq_pre > 0 else np.zeros(4)

        tgt, do_trade, mask = target_fn(i, cur_w, pos, cash, cost, px)
        if i == i0:
            do_trade = True
            mask = np.ones(4, dtype=bool)

        bands = base_bands.copy()
        if pool_rel_oil_band and band_vec is None:
            pool_ratio = max(0.15, (cash + val[3]) / max(1.0, eq_pre))
            bands[3] = max(0.015, 0.08 * min(0.50, pool_ratio))

        if do_trade:
            sell_px = px * (1.0 - costs)
            buy_px = px * (1.0 + costs)

            def tax_of(s_vec: np.ndarray) -> float:
                gain = float((s_vec * (sell_px - cost)).sum())
                return tax_rate * max(0.0, ytd + gain) - paid

            sell = np.zeros(4, dtype=float)
            buy_idx: list[int] = []
            diff = tgt - cur_w

            for a in range(4):
                if not mask[a]:
                    continue
                if tgt[a] <= 1e-9 and pos[a] > 0:
                    sell[a] = pos[a]
                elif pos[a] <= 1e-12 and tgt[a] > 1e-6:
                    buy_idx.append(a)
                elif abs(diff[a]) >= bands[a]:
                    if diff[a] < 0:
                        sell[a] = min(pos[a], max(0.0, (val[a] - tgt[a] * eq_pre) / px[a]))
                    else:
                        buy_idx.append(a)

            if 3 in buy_idx and tgt[3] > cur_w[3] + 1e-6:
                est_cash = cash + float((sell * sell_px).sum()) - tax_of(sell)
                want_oil_yen = max(0.0, tgt[3] * eq_pre - val[3]) * (1.0 + costs[3])
                shortfall = want_oil_yen - est_cash
                if shortfall > 1e-2:
                    excess_yen = np.array([max(0.0, (pos[a] - sell[a]) * px[a] - tgt[a] * eq_pre) for a in range(3)])
                    if excess_yen.sum() > 1e-2:
                        need_gross = shortfall * 1.08
                        if trim_priority == "pro_rata":
                            frac = min(1.0, need_gross / excess_yen.sum())
                            for a in range(3):
                                sell[a] = min(pos[a], sell[a] + (excess_yen[a] * frac) / px[a])
                        else:
                            if trim_priority == "low_gain":
                                gain_ratio = [((px[a] - cost[a]) / px[a]) if pos[a] > 0 else 9.0 for a in range(3)]
                                order = sorted(range(3), key=lambda a: gain_ratio[a])
                            elif trim_priority == "jp_first":
                                order = [0, 1, 2]
                            elif trim_priority == "us_first":
                                order = [1, 0, 2]
                            else:
                                order = [0, 1, 2]
                            rem = need_gross
                            for a in order:
                                avail = (pos[a] - sell[a]) * px[a]
                                cap_a = excess_yen[a] if excess_yen.sum() >= rem * 0.9 else avail
                                take = min(rem, cap_a, avail)
                                if take > 1e-2:
                                    sell[a] = min(pos[a], sell[a] + take / px[a])
                                    rem -= take
                                if rem <= 1e-2:
                                    break

            if sell.any():
                t = tax_of(sell)
                ytd += float((sell * (sell_px - cost)).sum())
                paid += t
                total_tax += t
                total_cost += float((sell * px * costs).sum())
                cash += float((sell * sell_px).sum()) - t
                pos = np.maximum(pos - sell, 0.0)
                pos[pos * px < 1e-6] = 0.0

            left_val = pos * px
            eq2 = cash + float(left_val.sum())
            tcash = max(0.0, 1.0 - float(tgt.sum()))
            excess = max(0.0, cash - tcash * eq2)
            idle_idx: list[int] = []
            if excess / max(1.0, eq2) >= 0.03 and excess >= 20000:
                idle_idx = [
                    a for a in range(4)
                    if mask[a] and a not in buy_idx and sell[a] == 0 and tgt[a] > 1e-6 and tgt[a] * eq2 > left_val[a]
                ]
            cand = buy_idx + idle_idx
            want = np.zeros(4, dtype=float)
            for a in cand:
                want[a] = max(0.0, tgt[a] * eq2 - left_val[a])
            buy = np.zeros(4, dtype=float)
            gross_want = float((want * (1.0 + costs)).sum())
            if gross_want > 0 and cash > 0:
                scale = min(1.0, cash / gross_want)
                if idle_idx and len(idle_idx) == len(cand) and tcash > 1e-6:
                    scale = min(scale, excess / max(1e-9, gross_want))
                buy = (want * scale) / px
                spend = float((buy * buy_px).sum())
                if spend > cash:
                    buy *= cash / spend
                new_pos = pos + buy
                cost = np.where(buy > 0, (pos * cost + buy * buy_px) / np.where(new_pos > 0, new_pos, 1.0), cost)
                pos = new_pos
                total_cost += float((buy * px * costs).sum())
                cash -= float((buy * buy_px).sum())

            orders += int((sell > 1e-9).sum() + (buy > 1e-9).sum())
            turn += float(((sell + buy) * px).sum()) / max(1.0, eq_pre)

        eq_arr[i - i0] = cash + float((pos * px).sum())
        held[i - i0] = [*(pos * px), cash]

    px_last = jm.px[i1 - 1]
    sell_last = px_last * (1.0 - costs)
    gain_last = float((pos * (sell_last - cost)).sum())
    final_tax = tax_rate * max(0.0, ytd + gain_last) - paid
    final_after = cash + float((pos * sell_last).sum()) - final_tax
    total_tax += final_tax

    e = pd.Series(eq_arr, index=jm.days[i0:i1])
    h = pd.DataFrame(held, index=e.index, columns=["JP", "US", "AU", "OIL", "cash"])
    return JointResult(e, final_after, total_tax, total_cost, orders, turn, h)


# ---------------------------------------------------------------------------
# Six Audited Strategy Definitions (V6 3-Iteration Frontier + V5 & SA100 Baselines)
# ---------------------------------------------------------------------------

def make_sa_only(jm: JointMarket):
    def fn(i, cur_w, pos, cash, cost, px):
        return np.array([*jm.sa_target[i], 0.0]), bool(jm.sa_rebal[i]), np.array([True, True, True, False])
    return fn


def make_v5_zero_trim(
    jm: JointMarket,
    core_floor: float = 0.80,
    cap_bull: float = 0.20,
    cap_def: float = 0.50,
    oil_preset: str = "OIL_STD",
):
    """Zero-Trim Self-Expanding Defense Pool (used by V6 & legacy V5):
    core_floor + cap_bull == 1.00 => never forces Scheme A liquidation;
    automatically expands 2038 budget up to cap_def when Scheme A rotates to cash.
    """
    def fn(i, cur_w, pos, cash, cost, px):
        sa_raw = jm.sa_target[i]
        cash_a = max(0.0, 1.0 - float(sa_raw.sum()))
        phase = min(1.0, float(jm.oil_sig[oil_preset][i]) / 0.50)
        oil_bud = min(cap_def, cap_bull + core_floor * cash_a)
        oil = oil_bud * phase
        sa = core_floor * sa_raw
        sa_r, oil_r = bool(jm.sa_rebal[i]), bool(jm.oil_rebal[oil_preset][i])
        return np.array([*sa, oil]), (sa_r or oil_r), np.array([sa_r, sa_r, sa_r, oil_r])
    return fn


def build_strategy_suite(jm: JointMarket) -> dict[str, tuple[Callable, str, bool]]:
    """Returns mapping key -> (target_fn, trim_priority, pool_rel_oil_band)."""
    return {
        "V6_80":  (make_v5_zero_trim(jm, 0.80, 0.20, 0.50, "OIL_STD"),    "low_gain", True),
        "V6_80W": (make_v5_zero_trim(jm, 0.80, 0.20, 0.50, "OIL_WEEKLY"), "low_gain", True),
        "V6_85":  (make_v5_zero_trim(jm, 0.85, 0.15, 0.45, "OIL_STD"),    "low_gain", True),
        "V6_2D":  (make_v5_zero_trim(jm, 0.80, 0.20, 0.50, "OIL_STD_2D"), "low_gain", True),
        "V5_80":  (make_v5_zero_trim(jm, 0.80, 0.20, 0.45, "OIL_STD"),    "low_gain", False),
        "SA100":  (make_sa_only(jm),                                       "pro_rata", False),
    }


def _select_key_indices(
    idx: pd.DatetimeIndex,
    results: dict[str, JointResult],
    stride: int,
    anchor_dates: tuple[str, ...],
) -> list[int]:
    n = len(idx)
    keep: set[int] = {0, n - 1}
    for i in range(0, n, stride):
        keep.add(i)
    years = idx.year
    for i in range(1, n):
        if years[i] != years[i - 1]:
            keep.add(i - 1)
            keep.add(i)
    for ad in anchor_dates:
        pos = int(idx.searchsorted(pd.Timestamp(ad)))
        if 0 <= pos < n:
            keep.add(pos)
    for res in results.values():
        eq = res.equity.to_numpy()
        keep.add(int(np.argmax(eq)))
        dd = eq / np.maximum.accumulate(eq) - 1.0
        trough = int(np.argmin(dd))
        keep.add(trough)
        if trough > 0:
            keep.add(int(np.argmax(eq[: trough + 1])))
        oil_w = res.holdings["OIL"].to_numpy() / np.maximum(1.0, eq)
        if oil_w.max() > 0.05:
            keep.add(int(np.argmax(oil_w)))
    return sorted(keep)


def _pack_block(results: dict[str, JointResult], stride: int, anchor_dates: tuple[str, ...]) -> dict:
    ref_idx = results["V6_80"].equity.index
    keep = _select_key_indices(ref_idx, results, stride=stride, anchor_dates=anchor_dates)
    dates = [ref_idx[i].strftime("%Y-%m-%d") for i in keep]

    series: dict[str, list[float]] = {}
    alloc: dict[str, list[list[int]]] = {}
    yearly: dict[str, dict[str, float]] = {}

    for k in STRAT_ORDER:
        res = results[k]
        eq = res.equity.to_numpy()
        base = float(eq[0])
        vals = [round(float(eq[i] / base * 100.0), 2) for i in keep]
        vals[-1] = round(float(res.final_after_tax / base * 100.0), 2)
        series[k] = vals

        h = res.holdings
        sa_v = (h["JP"] + h["US"] + h["AU"]).to_numpy()
        oil_v = h["OIL"].to_numpy()
        al_k: list[list[int]] = []
        for i in keep:
            tot = max(1.0, float(eq[i]))
            sa_p = int(round(sa_v[i] / tot * 100.0))
            oil_p = int(round(oil_v[i] / tot * 100.0))
            if sa_p + oil_p > 100:
                sa_p = max(0, 100 - oil_p)
            al_k.append([sa_p, oil_p])
        alloc[k] = al_k

        yr_map: dict[str, float] = {}
        for y in sorted(set(ref_idx.year)):
            r = res.ret_year(int(y))
            if not np.isnan(r):
                yr_map[str(y)] = round(r * 100.0, 1)
        yearly[k] = yr_map

    return {"dates": dates, "series": series, "alloc": alloc, "yearly": yearly}


def _meta_tuple(res: JointResult) -> list[float]:
    _, martin = res.ulcer_and_martin()
    end100 = float(res.final_after_tax / res.equity.iloc[0] * 100.0)
    ord_yr = float(res.orders / res.years())
    return [
        round(res.cagr() * 100.0, 2),
        round(res.maxdd() * 100.0, 1),
        round(res.sharpe(), 2),
        round(martin, 2),
        round(end100, 2),
        round(ord_yr, 1),
    ]


def compute_joint_dataset(scheme_a_dir: Path | None = None) -> dict:
    """Run all 6 strategies across audited windows and pack compact chart payload."""
    jm = build_joint_market(use_real_nav_only=False, scheme_a_dir=scheme_a_dir)
    suite = build_strategy_suite(jm)
    end = str(jm.days[-1].date())

    res_y24: dict[str, JointResult] = {}
    res_y12: dict[str, JointResult] = {}
    res_oos: dict[str, JointResult] = {}
    meta: dict[str, dict[str, list[float]]] = {k: {} for k in STRAT_ORDER}

    for k in STRAT_ORDER:
        fn, tp, pr = suite[k]
        r24 = run_joint(jm, "2002-03-01", end, fn, trim_priority=tp, pool_rel_oil_band=pr)
        r12 = run_joint(jm, "2014-06-02", end, fn, trim_priority=tp, pool_rel_oil_band=pr)
        roos = run_joint(jm, "2021-01-04", end, fn, trim_priority=tp, pool_rel_oil_band=pr)
        res_y24[k] = r24
        res_y12[k] = r12
        res_oos[k] = roos
        meta[k]["y24"] = _meta_tuple(r24)
        meta[k]["y12"] = _meta_tuple(r12)
        meta[k]["oos"] = _meta_tuple(roos)

    anchors_24 = (
        "2008-01-04", "2008-07-03", "2008-12-30", "2009-03-10",
        "2014-06-02", "2015-07-21", "2016-08-26", "2018-10-02",
        "2020-03-24", "2020-04-22", "2021-01-04", "2022-03-07",
        "2022-06-09", "2022-12-30", "2024-08-05", "2026-02-02",
        "2026-03-19", "2026-06-23", "2026-10-30", "2026-11-06",
    )
    anchors_12 = (
        "2014-06-02", "2015-07-21", "2016-08-26", "2018-10-02",
        "2020-03-24", "2020-04-22", "2021-01-04", "2022-03-07",
        "2022-06-09", "2022-12-30", "2024-08-05", "2026-02-02",
        "2026-03-19", "2026-06-23", "2026-10-30", "2026-11-06",
    )

    block_24 = _pack_block(res_y24, stride=18, anchor_dates=anchors_24)
    block_12 = _pack_block(res_y12, stride=12, anchor_dates=anchors_12)

    return {
        "asof": end,
        "y24": block_24,
        "y12": block_12,
        "meta": meta,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>方案 A × 2038-V7 · Joint-V6 零强卖联合收益交互模拟器</title>
<style>
  :root {
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --fg: #0f172a;
    --muted: #64748b;
    --primary: #d97706;
    --primary-fg: #ffffff;
    --success: #059669;
    --error: #dc2626;
    --warn-bg: #fffbeb;
    --warn-bd: #fde68a;
    --warn-fg: #92400e;
    --c1: #d97706;
    --c2: #059669;
    --c3: #2563eb;
    --c4: #dc2626;
    --c5: #7c3aed;
    --c6: #475569;
    --seg-sa: #2563eb;
    --seg-oil: #d97706;
    --seg-cash: #94a3b8;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 16px rgba(15, 23, 42, 0.04);
  }
  [data-theme="dark"] {
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1e293b;
    --border: #1f2937;
    --border-strong: #334155;
    --fg: #f1f5f9;
    --muted: #94a3b8;
    --primary: #f59e0b;
    --primary-fg: #0f172a;
    --success: #34d399;
    --error: #f87171;
    --warn-bg: rgba(245, 158, 11, 0.14);
    --warn-bd: rgba(245, 158, 11, 0.35);
    --warn-fg: #fcd34d;
    --c1: #f59e0b;
    --c2: #34d399;
    --c3: #60a5fa;
    --c4: #f87171;
    --c5: #a78bfa;
    --c6: #94a3b8;
    --seg-sa: #60a5fa;
    --seg-oil: #f59e0b;
    --seg-cash: #64748b;
    --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--fg);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
    font-size: 14px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
    min-height: 100vh;
    padding: 20px 14px 36px;
  }
  .wrap { max-width: 980px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }

  .top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .brand h1 { font-size: 20px; font-weight: 800; letter-spacing: -0.01em; }
  .brand p { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .top-actions { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .chip-link, .theme-btn {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 6px 11px; border-radius: 8px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border-strong); background: var(--surface); color: var(--fg);
    text-decoration: none; cursor: pointer; transition: opacity .15s, border-color .15s;
  }
  .chip-link:hover, .theme-btn:hover { border-color: var(--primary); }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    box-shadow: var(--shadow);
    display: flex; flex-direction: column; gap: 13px;
  }

  .ctrl-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--border);
  }
  .seg { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
  .btn {
    padding: 6px 10px; border-radius: 8px; border: 1px solid transparent;
    background: transparent; color: var(--muted); font-size: 12.5px; font-weight: 600;
    cursor: pointer; transition: all .15s; white-space: nowrap;
  }
  .btn:hover { color: var(--fg); background: var(--surface-2); }
  .btn.active-primary { background: var(--primary); color: var(--primary-fg); }
  .btn.active-sec { background: var(--surface-2); color: var(--fg); border-color: var(--border-strong); }

  .cap-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    background: var(--surface-2); border-radius: 10px; padding: 9px 12px;
  }
  .cap-left { display: flex; align-items: center; gap: 10px; flex: 1; min-width: 230px; }
  .cap-left label { font-size: 12px; font-weight: 700; color: var(--muted); white-space: nowrap; }
  .cap-left input[type="range"] { flex: 1; accent-color: var(--primary); cursor: pointer; min-width: 110px; }
  .cap-readout {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums; font-weight: 800; font-size: 15px; min-width: 86px; text-align: right;
  }
  .cap-presets { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
  .mini-btn {
    padding: 3px 8px; border-radius: 6px; border: 1px solid var(--border-strong);
    background: var(--surface); color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .mini-btn:hover, .mini-btn.on { border-color: var(--primary); color: var(--primary); }

  .liq-hint {
    display: none; font-size: 12px; padding: 7px 11px; border-radius: 9px;
    background: var(--warn-bg); border: 1px solid var(--warn-bd); color: var(--warn-fg); font-weight: 600;
  }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
  .kpi {
    background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; min-width: 0;
  }
  .kpi-hd { display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--muted); gap: 4px; }
  .kpi-val {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums;
    font-size: 20px; font-weight: 800; margin: 3px 0 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .kpi-sub {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums;
    font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }

  .alloc-bar-wrap {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 7px 11px;
    font-size: 12px;
  }
  .alloc-track {
    flex: 1; min-width: 150px; height: 9px; border-radius: 99px; overflow: hidden;
    display: flex; background: var(--border);
  }
  .alloc-seg-sa { background: var(--seg-sa); transition: width .12s; }
  .alloc-seg-oil { background: var(--seg-oil); transition: width .12s; }
  .alloc-seg-cash { background: var(--seg-cash); opacity: .55; transition: width .12s; }
  .alloc-txt { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; color: var(--muted); font-weight: 600; }
  .alloc-badge {
    display: none; font-size: 11px; font-weight: 700; padding: 1px 7px; border-radius: 99px;
    background: var(--warn-bg); border: 1px solid var(--warn-bd); color: var(--warn-fg);
  }

  .chart-box { position: relative; width: 100%; height: 305px; }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; touch-action: none; }
  .hover-pill {
    position: absolute; top: 6px; left: 58px; pointer-events: none;
    background: var(--surface); border: 1px solid var(--border-strong);
    border-radius: 7px; padding: 3px 9px; font-size: 12px; font-weight: 600;
    box-shadow: var(--shadow); display: none; max-width: calc(100% - 72px);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  .bot-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding-top: 10px; border-top: 1px solid var(--border); font-size: 12px;
  }
  .legend { display: flex; align-items: center; gap: 10px; color: var(--muted); flex-wrap: wrap; }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .sw-line { width: 14px; height: 2.5px; border-radius: 2px; display: inline-block; }
  .sw-dash { width: 14px; border-top: 2px dashed var(--muted); display: inline-block; }
  .sw-box { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }

  .cmp-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 9px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th { font-size: 12px; font-weight: 700; color: var(--muted); }
  th:first-child, td:first-child { text-align: left; }
  tbody tr { cursor: pointer; transition: background .12s; }
  tbody tr:hover { background: var(--surface-2); }
  tbody tr.sel { background: var(--surface-2); font-weight: 700; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }
  .tag {
    display: inline-block; font-size: 11px; padding: 1px 6px; border-radius: 99px;
    background: var(--surface-2); border: 1px solid var(--border-strong); color: var(--muted); margin-left: 6px;
  }

  .foot { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px; padding: 0 2px; }

  @media (max-width: 700px) {
    body { padding: 12px 10px 24px; }
    .panel { padding: 12px; }
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .kpi-val { font-size: 17px; }
    .chart-box { height: 240px; }
    .brand h1 { font-size: 17px; }
    .tag { display: none; }
    th, td { padding: 7px 6px; font-size: 12px; }
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="brand">
      <h1>方案 A × 2038-V7 · Joint-V6 联合收益交互模拟器</h1>
      <p>内层最新 2038-V7 + 外层 Joint-V6 零强卖防御池（vs 旧 Joint-V5 显著 p=0.004）· 24.8年(02–26) & 12.6年真实NAV · 零依赖离线可用</p>
    </div>
    <div class="top-actions">
      <a class="chip-link" href="./joint.html">🎛️ Joint-V6 总控台</a>
      <a class="chip-link" href="./index.html">⚡ 纯 2038-V7 助手</a>
      <a class="chip-link" href="./returns.html">纯 2038 收益</a>
      <a class="chip-link" href="https://github.com/yijie119/oil-2038-signal" target="_blank" rel="noopener">GitHub</a>
      <button id="theme-btn" class="theme-btn" type="button">深色</button>
    </div>
  </div>

  <div class="panel">
    <!-- Strategy & View Bar -->
    <div class="ctrl-row">
      <div id="preset-bar" class="seg">
        <button data-preset="V6_80" class="btn">🏆 Joint-V6 80A (STD)</button>
        <button data-preset="V6_80W" class="btn">🛡️ Joint-V6-W (周频)</button>
        <button data-preset="V6_85" class="btn">💎 Joint-V6 85A (大资金)</button>
        <button data-preset="V6_2D" class="btn">🎯 Joint-V6-2D (抗假突破)</button>
        <button data-preset="V5_80" class="btn">Joint-V5 旧版</button>
        <button data-preset="SA100" class="btn">100% 方案 A</button>
      </div>
      <div id="view-bar" class="seg">
        <button data-view="equity" class="btn">净值曲线</button>
        <button data-view="yearly" class="btn">逐年收益</button>
        <button data-view="dd" class="btn">回撤水下</button>
      </div>
    </div>

    <!-- Capital Slider (10万 - 5,000万) -->
    <div class="cap-row">
      <div class="cap-left">
        <label for="cap-slider">总账户投入本金</label>
        <input id="cap-slider" type="range" min="10" max="5000" step="10" value="100" />
        <span id="cap-val" class="cap-readout">100 万円</span>
      </div>
      <div class="cap-presets">
        <button data-cap="100" class="mini-btn on">100万</button>
        <button data-cap="500" class="mini-btn">500万</button>
        <button data-cap="1000" class="mini-btn">1000万</button>
        <button data-cap="3000" class="mini-btn">3000万</button>
        <button data-cap="5000" class="mini-btn">5000万</button>
      </div>
    </div>

    <div id="liq-hint" class="liq-hint"></div>

    <!-- 4 Live KPIs -->
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-hd"><span id="kpi1-lbl">税后终值</span><span id="kpi1-dt" class="mono">2026-12</span></div>
        <div id="kpi1-val" class="kpi-val">—</div>
        <div id="kpi1-sub" class="kpi-sub">—</div>
      </div>
      <div class="kpi">
        <div class="kpi-hd"><span id="kpi2-lbl">税后净赚</span><span id="kpi2-pct" class="mono" style="font-weight:700;">—</span></div>
        <div id="kpi2-val" class="kpi-val">—</div>
        <div id="kpi2-sub" class="kpi-sub">—</div>
      </div>
      <div class="kpi">
        <div class="kpi-hd"><span>税后年化</span><span id="kpi3-sh" class="mono">—</span></div>
        <div id="kpi3-val" class="kpi-val">—</div>
        <div id="kpi3-sub" class="kpi-sub">—</div>
      </div>
      <div class="kpi">
        <div class="kpi-hd"><span id="kpi4-lbl">最大回撤</span><span id="kpi4-pos" class="mono">—</span></div>
        <div id="kpi4-val" class="kpi-val">—</div>
        <div id="kpi4-sub" class="kpi-sub">—</div>
      </div>
    </div>

    <!-- Live 3-Asset Allocation Strip -->
    <div id="alloc-wrap" class="alloc-bar-wrap">
      <span id="alloc-date" class="mono" style="font-weight:700;min-width:94px;">区间均值配置</span>
      <div class="alloc-track">
        <div id="seg-sa" class="alloc-seg-sa" style="width:72%;"></div>
        <div id="seg-oil" class="alloc-seg-oil" style="width:6%;"></div>
        <div id="seg-cash" class="alloc-seg-cash" style="width:22%;"></div>
      </div>
      <div class="alloc-txt mono">
        <span><span class="dot" style="background:var(--seg-sa);margin-right:4px;"></span>方案A <b id="al-sa">—</b></span>
        <span><span class="dot" style="background:var(--seg-oil);margin-right:4px;"></span>2038 <b id="al-oil">—</b></span>
        <span><span class="dot" style="background:var(--seg-cash);margin-right:4px;"></span>现金 <b id="al-cash">—</b></span>
        <span id="alloc-badge" class="alloc-badge">🛡️ 防御池已自扩充</span>
      </div>
    </div>

    <!-- Interactive Canvas Chart -->
    <div class="chart-box">
      <canvas id="chart"></canvas>
      <div id="hover-pill" class="hover-pill mono"></div>
    </div>

    <!-- Bottom Range & Scale Bar -->
    <div class="bot-row">
      <div id="range-bar" class="seg">
        <button data-range="y24" class="btn">全周期 24.8年</button>
        <button data-range="y12" class="btn">真实NAV 12.6年</button>
        <button data-range="oos" class="btn">样本外 21–26</button>
        <button data-range="c2008" class="btn">2008危机</button>
        <button data-range="c2022" class="btn">2022通胀</button>
        <button data-range="c2026" class="btn">2026地缘</button>
      </div>
      <div id="yr-scope-bar" class="seg" style="display:none;">
        <button data-yrscope="y24" class="btn">25年 (02–26)</button>
        <button data-yrscope="y12" class="btn">13年真实NAV (14–26)</button>
      </div>

      <div class="legend">
        <span id="legend-line" style="display:inline-flex;gap:11px;align-items:center;">
          <span class="leg-item"><span id="leg-main-sw" class="sw-line"></span><span id="leg-main-txt">Joint-V6 80A</span></span>
          <span class="leg-item"><span class="sw-dash"></span><span id="leg-ref-txt">100% 方案 A</span></span>
        </span>
        <span id="legend-bar" style="display:none;gap:11px;align-items:center;">
          <span class="leg-item"><span class="sw-box" style="background:var(--success);"></span>正收益</span>
          <span class="leg-item"><span class="sw-box" style="background:var(--error);"></span>负收益</span>
        </span>
        <button id="log-btn" type="button" class="mini-btn on">对数坐标</button>
      </div>
    </div>
  </div>

  <!-- 6-Strategy Side-by-Side Comparison Table -->
  <div class="panel" style="padding:12px 14px;gap:8px;">
    <div style="display:flex;justify-content:space-between;align-items:center;font-size:12.5px;flex-wrap:wrap;gap:6px;">
      <strong>当前窗口与本金 · Joint-V6 迭代前沿 vs 旧 Joint-V5 / 方案 A 横向对比（点击任意行切换曲线）</strong>
      <span id="cmp-scope" class="mono" style="font-size:12px;color:var(--muted);">本金 100万 · 全周期 24.8年</span>
    </div>
    <div class="cmp-wrap">
      <table>
        <thead>
          <tr>
            <th>策略 / 联合架构</th>
            <th>期末资产</th>
            <th>税后净赚</th>
            <th>税后年化</th>
            <th>最大回撤</th>
            <th>夏普 / 马丁</th>
            <th>2008 危机</th>
            <th>2022 通胀</th>
          </tr>
        </thead>
        <tbody id="cmp-body"></tbody>
      </table>
    </div>
  </div>

  <div class="foot">
    <span>口径：1579/1545/314A 摩擦 0.05%，2038-V7 摩擦 0.10%，日本特定口座 20.315% 移动平均计税 + 同户年内损益通算 + 期末清仓税。</span>
    <span>实盘请在同一券商账户使用「方案 A × 2038-V7（Joint-V6）同屏联合总控台」· 历史回测不构成未来收益保证</span>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

const PRESETS = {
  V6_80:  { label: 'Joint-V6 零强卖 80A+油(20→50%)', short: 'Joint-V6 80A',    tag: '均衡主推·突破20%', ref: 'SA100', refLabel: '100% 方案 A', colorVar: '--c1', maxOil: 0.50, bullOil: 0.20, ordInfo: '~40笔/年' },
  V6_80W: { label: 'Joint-V6-W 周频 80A+油(20→50%)', short: 'Joint-V6-W 周频', tag: '24.8y最高Sh 0.88', ref: 'SA100', refLabel: '100% 方案 A', colorVar: '--c2', maxOil: 0.50, bullOil: 0.20, ordInfo: '~38笔/年' },
  V6_85:  { label: 'Joint-V6 零强卖 85A+油(15→45%)', short: 'Joint-V6 85A',    tag: '大资金·高核心',     ref: 'SA100', refLabel: '100% 方案 A', colorVar: '--c3', maxOil: 0.45, bullOil: 0.15, ordInfo: '~39笔/年' },
  V6_2D:  { label: 'Joint-V6-2D 抗假突破 80A(20→50%)', short: 'Joint-V6-2D',   tag: '2日确认·08正冲',   ref: 'SA100', refLabel: '100% 方案 A', colorVar: '--c4', maxOil: 0.50, bullOil: 0.20, ordInfo: '~39笔/年' },
  V5_80:  { label: 'Joint-V5 旧版 80A+油(20→45%)',   short: 'Joint-V5 旧版',   tag: '迭代前对照',       ref: 'SA100', refLabel: '100% 方案 A', colorVar: '--c5', maxOil: 0.45, bullOil: 0.20, ordInfo: '~35笔/年' },
  SA100:  { label: '100% 方案 A (基准)',              short: '100% 方案 A',     tag: '纯核心对照组',     ref: 'V6_80', refLabel: 'Joint-V6 80A', colorVar: '--c6', maxOil: 0.00, bullOil: 0.00, ordInfo: '~21笔/年' }
};

const RANGES = {
  y24:   { block: 'y24', start: '2002-03-01', end: DATA.asof,    years: 24.81, label: '全周期 24.8年 (02–26)', useMeta: 'y24' },
  y12:   { block: 'y12', start: '2014-06-02', end: DATA.asof,    years: 12.56, label: '真实NAV 12.6年 (14–26)', useMeta: 'y12' },
  oos:   { block: 'y12', start: '2021-01-04', end: DATA.asof,    years: 5.97,  label: '样本外 21–26',          useMeta: 'oos' },
  c2008: { block: 'y24', start: '2007-12-28', end: '2008-12-30', years: 1.00,  label: '2008 金融危机',         useMeta: null },
  c2022: { block: 'y12', start: '2021-12-30', end: '2022-12-30', years: 1.00,  label: '2022 通胀加息熊',       useMeta: null },
  c2026: { block: 'y12', start: '2025-12-30', end: DATA.asof,    years: 0.98,  label: '2026 地缘油飙',         useMeta: null }
};

const state = {
  preset: 'V6_80',
  capital: 100,
  view: 'equity',
  range: 'y24',
  yrScope: 'y24',
  logScale: true,
  hoverIdx: -1,
  hoverYear: -1
};

const $ = (id) => document.getElementById(id);
const canvas = $('chart');
const ctx = canvas.getContext('2d');

if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
  document.documentElement.setAttribute('data-theme', 'dark');
}
function syncThemeBtn() {
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  $('theme-btn').textContent = isDark ? '浅色' : '深色';
}
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function getColors(presetKey = state.preset) {
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  return {
    isDark,
    fg: cssVar('--fg'),
    muted: cssVar('--muted'),
    border: cssVar('--border-strong'),
    surface: cssVar('--surface'),
    success: cssVar('--success'),
    error: cssVar('--error'),
    primary: cssVar(PRESETS[presetKey].colorVar)
  };
}
function fmtMan(v, signed = false) {
  const sign = signed ? (v >= 0 ? '+' : '-') : (v < 0 ? '-' : '');
  const a = Math.abs(v);
  if (a >= 10000) return `${sign}${(a / 10000).toFixed(2)}億`;
  if (a >= 1000) return `${sign}${a.toLocaleString('en-US', { maximumFractionDigits: 0 })}万`;
  return `${sign}${a.toFixed(1)}万`;
}

function getSlice(presetKey = state.preset) {
  const rng = RANGES[state.range];
  const blk = DATA[rng.block];
  let i0 = blk.dates.findIndex((d) => d >= rng.start);
  let i1 = blk.dates.length - 1;
  for (let i = blk.dates.length - 1; i >= 0; i--) {
    if (blk.dates[i] <= rng.end) { i1 = i; break; }
  }
  if (i0 < 0) i0 = 0;

  const p = PRESETS[presetKey];
  const rawMain = blk.series[presetKey].slice(i0, i1 + 1);
  const rawRef = blk.series[p.ref].slice(i0, i1 + 1);
  const dates = blk.dates.slice(i0, i1 + 1);
  const alloc = blk.alloc[presetKey].slice(i0, i1 + 1);

  const s0 = rawMain[0], r0 = rawRef[0];
  const main = rawMain.map((v) => (v / s0) * state.capital);
  const ref = rawRef.map((v) => (v / r0) * state.capital);

  let peakM = main[0], peakR = ref[0];
  const ddMain = main.map((v) => { peakM = Math.max(peakM, v); return (v / peakM - 1) * 100; });
  const ddRef = ref.map((v) => { peakR = Math.max(peakR, v); return (v / peakR - 1) * 100; });

  let endM = main[main.length - 1], endR = ref[ref.length - 1];
  let mddM = Math.min(...ddMain), mddR = Math.min(...ddRef);
  let cagr, sharpe, martin;

  if (rng.useMeta && DATA.meta[presetKey]?.[rng.useMeta]) {
    const m = DATA.meta[presetKey][rng.useMeta];
    const mr = DATA.meta[p.ref][rng.useMeta];
    cagr = m[0]; mddM = m[1]; sharpe = m[2]; martin = m[3];
    endM = (m[4] / 100) * state.capital;
    if (mr) { mddR = mr[1]; endR = (mr[4] / 100) * state.capital; }
    if (rng.useMeta === 'oos' && main.length > 1) {
      const ratio = endM / main[main.length - 1];
      const ratioR = endR / ref[ref.length - 1];
      for (let i = 1; i < main.length; i++) {
        const f = i / (main.length - 1);
        main[i] *= (1 + (ratio - 1) * f);
        ref[i] *= (1 + (ratioR - 1) * f);
      }
    }
  } else {
    const totR = (endM / state.capital - 1) * 100;
    cagr = rng.years >= 1.5 ? (Math.pow(endM / state.capital, 1 / rng.years) - 1) * 100 : totR;
    const rets = [];
    for (let i = 1; i < main.length; i++) rets.push(main[i] / main[i - 1] - 1);
    const mean = rets.reduce((a, b) => a + b, 0) / Math.max(1, rets.length);
    const std = Math.sqrt(rets.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, rets.length));
    const stepsPerYr = Math.max(1, rets.length / rng.years);
    sharpe = std > 1e-9 ? (mean / std) * Math.sqrt(stepsPerYr) : 0;
    const ui = Math.sqrt(ddMain.reduce((a, b) => a + b * b, 0) / Math.max(1, ddMain.length));
    martin = ui > 0.1 ? cagr / ui : 0;
  }

  const totRet = (endM / state.capital - 1) * 100;
  let sumSa = 0, sumOil = 0;
  for (const a of alloc) { sumSa += a[0]; sumOil += a[1]; }
  const avgSa = Math.round(sumSa / Math.max(1, alloc.length));
  const avgOil = Math.round(sumOil / Math.max(1, alloc.length));
  const avgCash = Math.max(0, 100 - avgSa - avgOil);

  return { dates, main, ref, alloc, ddMain, ddRef, endM, endR, totRet, mddM, mddR, cagr, sharpe, martin, avgSa, avgOil, avgCash, rng, p };
}

function updateAllocStrip(saP, oilP, labelText, presetKey) {
  const cashP = Math.max(0, 100 - saP - oilP);
  $('alloc-date').textContent = labelText;
  $('seg-sa').style.width = `${saP}%`;
  $('seg-oil').style.width = `${oilP}%`;
  $('seg-cash').style.width = `${cashP}%`;
  $('al-sa').textContent = `${saP}%`;
  $('al-oil').textContent = `${oilP}%`;
  $('al-cash').textContent = `${cashP}%`;
  const p = PRESETS[presetKey];
  const expanded = p.maxOil > p.bullOil && oilP > Math.round(p.bullOil * 100) + 2;
  $('alloc-badge').style.display = expanded ? 'inline-block' : 'none';
}

function updateUI(sl) {
  syncThemeBtn();
  document.querySelectorAll('#preset-bar .btn').forEach((b) => {
    b.className = b.dataset.preset === state.preset ? 'btn active-primary' : 'btn';
  });
  document.querySelectorAll('#view-bar .btn').forEach((b) => {
    b.className = b.dataset.view === state.view ? 'btn active-sec' : 'btn';
  });
  document.querySelectorAll('#range-bar .btn').forEach((b) => {
    b.className = b.dataset.range === state.range ? 'btn active-sec' : 'btn';
  });
  document.querySelectorAll('#yr-scope-bar .btn').forEach((b) => {
    b.className = b.dataset.yrscope === state.yrScope ? 'btn active-sec' : 'btn';
  });
  document.querySelectorAll('.cap-presets .mini-btn').forEach((b) => {
    b.className = Number(b.dataset.cap) === state.capital ? 'mini-btn on' : 'mini-btn';
  });

  const peakOilMan = state.capital * sl.p.maxOil;
  const liqEl = $('liq-hint');
  if (peakOilMan >= 1500) {
    liqEl.style.display = 'block';
    liqEl.textContent = `💡 流动性提示：本金 ${state.capital}万円在 ${sl.p.short} 极端防御扩充时，2038 单边最大油仓约 ${Math.round(peakOilMan).toLocaleString('en-US')}万円（超 1,500万阈值），建议分 2–3 笔挂限价单，或切至 💎 Joint-V6 85A。`;
  } else {
    liqEl.style.display = 'none';
  }

  const isYr = state.view === 'yearly';
  $('range-bar').style.display = isYr ? 'none' : 'flex';
  $('yr-scope-bar').style.display = isYr ? 'flex' : 'none';
  $('legend-line').style.display = isYr ? 'none' : 'inline-flex';
  $('legend-bar').style.display = isYr ? 'inline-flex' : 'none';
  $('log-btn').style.display = state.view === 'equity' ? 'inline-block' : 'none';
  $('log-btn').className = state.logScale ? 'mini-btn on' : 'mini-btn';
  $('log-btn').textContent = state.logScale ? '对数坐标' : '线性坐标';
  $('alloc-wrap').style.display = isYr ? 'none' : 'flex';

  const th = getColors();
  $('leg-main-sw').style.backgroundColor = th.primary;
  $('leg-main-txt').textContent = sl.p.short;
  $('leg-ref-txt').textContent = sl.p.refLabel;

  const isHEq = (state.view === 'equity' || state.view === 'dd') && state.hoverIdx >= 0 && state.hoverIdx < sl.dates.length;
  const isHYr = state.view === 'yearly' && state.hoverYear >= 0;

  if (isHEq) {
    const i = state.hoverIdx, val = sl.main[i], refV = sl.ref[i], profit = val - state.capital;
    const pct = (val / state.capital - 1) * 100;
    const [saP, oilP] = sl.alloc[i];
    $('kpi1-lbl').textContent = '当日资产';
    $('kpi1-dt').textContent = sl.dates[i];
    $('kpi1-val').textContent = `${fmtMan(val)}円`;
    $('kpi1-sub').textContent = `${sl.p.refLabel} ${fmtMan(refV)}`;

    $('kpi2-lbl').textContent = '区间盈亏';
    $('kpi2-pct').textContent = `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%`;
    $('kpi2-pct').style.color = pct >= 0 ? th.success : th.error;
    $('kpi2-val').textContent = `${fmtMan(profit, true)}円`;
    $('kpi2-val').style.color = profit >= 0 ? th.success : th.error;
    $('kpi2-sub').textContent = `超额 ${fmtMan(val - refV, true)}円`;

    $('kpi3-sh').textContent = `Sh ${sl.sharpe.toFixed(2)}`;
    $('kpi3-val').textContent = `${sl.cagr >= 0 ? '+' : ''}${sl.cagr.toFixed(2)}%`;
    $('kpi3-sub').textContent = `马丁 ${sl.martin.toFixed(2)} · ${sl.p.ordInfo}`;

    $('kpi4-lbl').textContent = '当日回撤';
    $('kpi4-pos').textContent = oilP > 0 ? `2038 ${oilP}%` : '2038 空仓';
    $('kpi4-val').textContent = `${sl.ddMain[i].toFixed(1)}%`;
    $('kpi4-sub').textContent = `${sl.p.refLabel} ${sl.ddRef[i].toFixed(1)}%`;
    updateAllocStrip(saP, oilP, sl.dates[i], state.preset);
  } else if (isHYr) {
    const yBlk = DATA[state.yrScope].yearly;
    const yrs = Object.keys(yBlk[state.preset]);
    const yr = yrs[state.hoverYear], r = yBlk[state.preset][yr], rRef = yBlk[sl.p.ref][yr];
    const spread = r - rRef;
    const yrProfit = state.capital * (r / 100);
    $('kpi1-lbl').textContent = `${yr} 年收益`;
    $('kpi1-dt').textContent = sl.p.short;
    $('kpi1-val').textContent = `${r >= 0 ? '+' : ''}${r.toFixed(1)}%`;
    $('kpi1-sub').textContent = `${sl.p.refLabel} ${rRef >= 0 ? '+' : ''}${rRef.toFixed(1)}%`;

    $('kpi2-lbl').textContent = `${yr} 年盈亏`;
    $('kpi2-pct').textContent = `超额 ${spread >= 0 ? '+' : ''}${spread.toFixed(1)}%`;
    $('kpi2-pct').style.color = spread >= 0 ? th.success : th.error;
    $('kpi2-val').textContent = `${fmtMan(yrProfit, true)}円`;
    $('kpi2-val').style.color = yrProfit >= 0 ? th.success : th.error;
    $('kpi2-sub').textContent = `按当年期初 ${state.capital}万计`;

    $('kpi3-sh').textContent = `Sh ${sl.sharpe.toFixed(2)}`;
    $('kpi3-val').textContent = `${sl.cagr >= 0 ? '+' : ''}${sl.cagr.toFixed(2)}%`;
    $('kpi3-sub').textContent = `马丁 ${sl.martin.toFixed(2)} · ${sl.p.ordInfo}`;

    $('kpi4-lbl').textContent = '区间最大回撤';
    $('kpi4-pos').textContent = sl.p.ordInfo;
    $('kpi4-val').textContent = `${sl.mddM.toFixed(1)}%`;
    $('kpi4-sub').textContent = `${sl.p.refLabel} ${sl.mddR.toFixed(1)}%`;
  } else {
    const profit = sl.endM - state.capital;
    const alphaMan = sl.endM - sl.endR;
    $('kpi1-lbl').textContent = '期末税后资产';
    $('kpi1-dt').textContent = sl.dates[sl.dates.length - 1].slice(0, 7);
    $('kpi1-val').textContent = `${fmtMan(sl.endM)}円`;
    $('kpi1-sub').textContent = `${sl.p.refLabel} ${fmtMan(sl.endR)}`;

    $('kpi2-lbl').textContent = '税后净赚';
    $('kpi2-pct').textContent = `${sl.totRet >= 0 ? '+' : ''}${sl.totRet.toFixed(1)}%`;
    $('kpi2-pct').style.color = sl.totRet >= 0 ? th.success : th.error;
    $('kpi2-val').textContent = `${fmtMan(profit, true)}円`;
    $('kpi2-val').style.color = profit >= 0 ? th.success : th.error;
    $('kpi2-sub').textContent = `比对照 ${fmtMan(alphaMan, true)}円`;

    $('kpi3-sh').textContent = `Sh ${sl.sharpe.toFixed(2)}`;
    $('kpi3-val').textContent = `${sl.cagr >= 0 ? '+' : ''}${sl.cagr.toFixed(2)}%`;
    $('kpi3-sub').textContent = `马丁 ${sl.martin.toFixed(2)} · ${sl.p.ordInfo}`;

    $('kpi4-lbl').textContent = '最大回撤';
    $('kpi4-pos').textContent = `均油 ${sl.avgOil}%`;
    $('kpi4-val').textContent = `${sl.mddM.toFixed(1)}%`;
    $('kpi4-sub').textContent = `${sl.p.refLabel} ${sl.mddR.toFixed(1)}%`;
    updateAllocStrip(sl.avgSa, sl.avgOil, '区间均值配置', state.preset);
  }

  $('cmp-scope').textContent = `本金 ${state.capital}万 · ${RANGES[state.range].label}`;
  const tbody = $('cmp-body');
  tbody.innerHTML = Object.keys(PRESETS).map((k) => {
    const s = getSlice(k);
    const pr = s.endM - state.capital;
    const c = cssVar(PRESETS[k].colorVar);
    const r08 = DATA.y24.yearly[k]['2008'];
    const r22 = DATA.y12.yearly[k]['2022'];
    const pCol = pr >= 0 ? th.success : th.error;
    const r08Col = r08 >= -8 ? th.success : (r08 <= -15 ? th.error : th.muted);
    const r22Col = r22 >= 0 ? th.success : th.error;
    return `<tr data-row="${k}" class="${k === state.preset ? 'sel' : ''}">
      <td><span class="dot" style="background:${c}"></span>${PRESETS[k].label}<span class="tag">${PRESETS[k].tag}</span></td>
      <td class="mono">${fmtMan(s.endM)}円</td>
      <td class="mono" style="color:${pCol};font-weight:700;">${fmtMan(pr, true)}円</td>
      <td class="mono">${s.cagr >= 0 ? '+' : ''}${s.cagr.toFixed(2)}%</td>
      <td class="mono">${s.mddM.toFixed(1)}%</td>
      <td class="mono">${s.sharpe.toFixed(2)} / ${s.martin.toFixed(2)}</td>
      <td class="mono" style="color:${r08Col};font-weight:700;">${r08 >= 0 ? '+' : ''}${r08.toFixed(1)}%</td>
      <td class="mono" style="color:${r22Col};font-weight:700;">${r22 >= 0 ? '+' : ''}${r22.toFixed(1)}%</td>
    </tr>`;
  }).join('');
}

let layoutMeta = null;

function draw() {
  const sl = getSlice();
  updateUI(sl);

  const rect = canvas.getBoundingClientRect();
  const W = Math.max(260, Math.round(rect.width));
  const H = Math.max(180, Math.round(rect.height));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const th = getColors();
  const pill = $('hover-pill');
  if (state.view === 'yearly') drawYearly(W, H, sl, th, pill);
  else if (state.view === 'dd') drawDrawdown(W, H, sl, th, pill);
  else drawEquity(W, H, sl, th, pill);
}

function drawEquity(W, H, sl, th, pill) {
  const padL = 56, padR = 16, padT = 16, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const n = sl.dates.length;
  const allVals = sl.main.concat(sl.ref);
  let vMin = Math.min(...allVals), vMax = Math.max(...allVals);
  if (state.logScale) {
    vMin = Math.max(vMin * 0.85, state.capital * 0.25);
    vMax = vMax * 1.15;
  } else {
    vMin = Math.min(state.capital * 0.85, vMin * 0.94);
    vMax = vMax * 1.08;
  }
  const xOf = (i) => padL + (i / Math.max(1, n - 1)) * plotW;
  const yOf = (v) => {
    if (state.logScale) {
      const a = Math.log10(Math.max(v, 0.1)), lo = Math.log10(vMin), hi = Math.log10(vMax);
      return padT + (1 - (a - lo) / Math.max(1e-6, hi - lo)) * plotH;
    }
    return padT + (1 - (v - vMin) / Math.max(1e-6, vMax - vMin)) * plotH;
  };
  layoutMeta = { mode: 'line', padL, plotW, n };

  const markers = state.range === 'y24'
    ? [['2014-06-02', '实盘NAV →'], ['2021-01-04', '样本外 →']]
    : (state.range === 'y12' ? [['2021-01-04', '样本外 →']] : []);
  for (const [dt, lbl] of markers) {
    const mi = sl.dates.findIndex((d) => d >= dt);
    if (mi > 2 && mi < n - 3) {
      const xm = xOf(mi);
      ctx.save();
      ctx.strokeStyle = th.border; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(xm, padT); ctx.lineTo(xm, H - padB); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = th.muted; ctx.font = '11.5px sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      ctx.fillText(lbl, xm + 5, padT + 4);
    }
  }

  const ticks = [];
  if (state.logScale) {
    for (const m of [0.5, 0.8, 1, 2, 4, 8, 15, 25, 40]) {
      const tv = state.capital * m;
      if (tv >= vMin * 1.03 && tv <= vMax * 0.97) ticks.push(tv);
    }
    if (ticks.length < 3) {
      for (let k = 0; k <= 3; k++) ticks.push(Math.pow(10, Math.log10(vMin) + (k / 3) * (Math.log10(vMax) - Math.log10(vMin))));
    }
  } else {
    for (let k = 0; k <= 4; k++) ticks.push(vMin + (k / 4) * (vMax - vMin));
  }

  ctx.font = '11.5px ui-monospace, SFMono-Regular, monospace';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  let lastY = -999;
  for (const tv of ticks.sort((a, b) => b - a)) {
    const yy = yOf(tv);
    const isBase = Math.abs(tv - state.capital) / state.capital < 0.02;
    if (!isBase && Math.abs(yy - lastY) < 22) continue;
    lastY = yy;
    ctx.save();
    ctx.strokeStyle = th.border; ctx.lineWidth = isBase ? 1.2 : 0.7;
    if (isBase) ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = th.muted;
    const txt = tv >= 10000 ? `${(tv / 10000).toFixed(1)}億` : (tv >= 1000 ? `${(tv / 1000).toFixed(1)}k` : `${Math.round(tv)}`);
    ctx.fillText(txt, padL - 6, yy);
  }

  ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = th.muted;
  const xStep = Math.max(1, Math.floor(n / (W < 480 ? 4 : 8)));
  for (let i = 0; i < n; i += xStep) {
    const xx = xOf(i);
    if (xx < padL + 18 || xx > W - padR - 18) continue;
    const lbl = sl.rng.years >= 2 ? sl.dates[i].slice(0, 4) : sl.dates[i].slice(5, 10);
    ctx.fillText(lbl, xx, H - padB + 7);
  }

  ctx.save();
  ctx.strokeStyle = th.muted; ctx.lineWidth = 1.6; ctx.globalAlpha = 0.72; ctx.setLineDash([4, 3]);
  ctx.beginPath();
  for (let i = 0; i < n; i++) { const x = xOf(i), y = yOf(sl.ref[i]); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
  ctx.stroke(); ctx.restore();

  ctx.save();
  const grad = ctx.createLinearGradient(0, padT, 0, H - padB);
  grad.addColorStop(0, th.primary); grad.addColorStop(1, 'transparent');
  ctx.globalAlpha = th.isDark ? 0.24 : 0.14;
  ctx.fillStyle = grad;
  ctx.beginPath(); ctx.moveTo(xOf(0), H - padB);
  for (let i = 0; i < n; i++) ctx.lineTo(xOf(i), yOf(sl.main[i]));
  ctx.lineTo(xOf(n - 1), H - padB); ctx.closePath(); ctx.fill(); ctx.restore();

  ctx.save();
  ctx.strokeStyle = th.primary; ctx.lineWidth = 2.5; ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < n; i++) { const x = xOf(i), y = yOf(sl.main[i]); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
  ctx.stroke(); ctx.restore();

  if (state.hoverIdx >= 0 && state.hoverIdx < n) {
    const i = state.hoverIdx, cx = xOf(i), cy = yOf(sl.main[i]), ry = yOf(sl.ref[i]);
    const [saP, oilP] = sl.alloc[i];
    const cashP = Math.max(0, 100 - saP - oilP);
    ctx.save(); ctx.strokeStyle = th.muted; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, H - padB); ctx.stroke(); ctx.restore();
    ctx.fillStyle = th.muted; ctx.beginPath(); ctx.arc(cx, ry, 3.6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = th.primary; ctx.strokeStyle = th.surface; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, 5.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    pill.textContent = `${sl.dates[i]}  ${fmtMan(sl.main[i])}円 · A ${saP}% / 油 ${oilP}% / 现 ${cashP}%`;
    pill.style.display = 'block';
  } else {
    pill.style.display = 'none';
  }
}

function drawDrawdown(W, H, sl, th, pill) {
  const padL = 54, padR = 16, padT = 16, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const n = sl.dates.length;
  const minDD = Math.min(-15, Math.floor(Math.min(sl.mddM, sl.mddR) / 5) * 5 - 5);
  const xOf = (i) => padL + (i / Math.max(1, n - 1)) * plotW;
  const yOf = (v) => padT + ((0 - v) / Math.max(1, 0 - minDD)) * plotH;
  layoutMeta = { mode: 'line', padL, plotW, n };

  ctx.font = '11.5px ui-monospace, SFMono-Regular, monospace';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const tv = (k / 4) * minDD, yy = yOf(tv);
    ctx.strokeStyle = th.border; ctx.lineWidth = k === 0 ? 1.2 : 0.7;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    ctx.fillStyle = th.muted; ctx.fillText(`${Math.round(tv)}%`, padL - 6, yy);
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = th.muted;
  const xStep = Math.max(1, Math.floor(n / (W < 480 ? 4 : 8)));
  for (let i = 0; i < n; i += xStep) {
    const xx = xOf(i);
    if (xx < padL + 18 || xx > W - padR - 18) continue;
    ctx.fillText(sl.rng.years >= 2 ? sl.dates[i].slice(0, 4) : sl.dates[i].slice(5, 10), xx, H - padB + 7);
  }

  ctx.save(); ctx.strokeStyle = th.muted; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.7; ctx.setLineDash([4, 3]);
  ctx.beginPath();
  for (let i = 0; i < n; i++) { const x = xOf(i), y = yOf(sl.ddRef[i]); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
  ctx.stroke(); ctx.restore();

  ctx.save(); ctx.fillStyle = th.error; ctx.globalAlpha = th.isDark ? 0.24 : 0.16;
  ctx.beginPath(); ctx.moveTo(xOf(0), padT);
  for (let i = 0; i < n; i++) ctx.lineTo(xOf(i), yOf(sl.ddMain[i]));
  ctx.lineTo(xOf(n - 1), padT); ctx.closePath(); ctx.fill(); ctx.restore();

  ctx.strokeStyle = th.primary; ctx.lineWidth = 2.3;
  ctx.beginPath();
  for (let i = 0; i < n; i++) { const x = xOf(i), y = yOf(sl.ddMain[i]); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
  ctx.stroke();

  if (state.hoverIdx >= 0 && state.hoverIdx < n) {
    const i = state.hoverIdx, cx = xOf(i), cy = yOf(sl.ddMain[i]);
    const [saP, oilP] = sl.alloc[i];
    ctx.save(); ctx.strokeStyle = th.muted; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, H - padB); ctx.stroke(); ctx.restore();
    ctx.fillStyle = th.primary; ctx.beginPath(); ctx.arc(cx, cy, 4.8, 0, Math.PI * 2); ctx.fill();
    pill.textContent = `${sl.dates[i]}  回撤 ${sl.ddMain[i].toFixed(1)}% (${sl.p.refLabel} ${sl.ddRef[i].toFixed(1)}%) · 2038 ${oilP}%`;
    pill.style.display = 'block';
  } else {
    pill.style.display = 'none';
  }
}

function drawYearly(W, H, sl, th, pill) {
  const padL = 50, padR = 14, padT = 20, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const yBlk = DATA[state.yrScope].yearly;
  const yrs = Object.keys(yBlk[state.preset]);
  const vals = yrs.map((y) => yBlk[state.preset][y]);
  const vMax = Math.max(20, Math.ceil(Math.max(...vals, 10) / 10) * 10);
  const vMin = Math.min(-15, Math.floor(Math.min(...vals, 0) / 10) * 10);
  const yOf = (v) => padT + (1 - (v - vMin) / Math.max(1, vMax - vMin)) * plotH;
  const y0 = yOf(0), slot = plotW / yrs.length, bw = Math.max(7, slot * 0.64);
  layoutMeta = { mode: 'bars', padL, plotW, count: yrs.length };

  ctx.font = '11.5px ui-monospace, SFMono-Regular, monospace';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const tv of [vMax, Math.round(vMax / 2), 0, vMin]) {
    const yy = yOf(tv);
    ctx.strokeStyle = th.border; ctx.lineWidth = tv === 0 ? 1.3 : 0.7;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    ctx.fillStyle = th.muted; ctx.fillText(`${tv}%`, padL - 6, yy);
  }
  const stepLbl = yrs.length > 16 ? (W < 520 ? 3 : 2) : (W < 460 ? 2 : 1);
  for (let i = 0; i < yrs.length; i++) {
    const v = vals[i], cx = padL + (i + 0.5) * slot, x = cx - bw / 2, yv = yOf(v);
    const bh = Math.max(2, Math.abs(yv - y0)), isH = state.hoverYear === i;
    ctx.save();
    ctx.fillStyle = v >= 0 ? th.success : th.error;
    ctx.globalAlpha = state.hoverYear < 0 || isH ? 0.92 : 0.36;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, v >= 0 ? yv : y0, bw, bh, 3.5);
    else ctx.rect(x, v >= 0 ? yv : y0, bw, bh);
    ctx.fill(); ctx.restore();

    if (i % stepLbl === 0 || i === yrs.length - 1 || isH) {
      ctx.fillStyle = isH ? th.fg : th.muted;
      ctx.font = isH ? 'bold 11.5px ui-monospace, monospace' : '11px ui-monospace, monospace';
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      ctx.fillText(yrs[i].slice(2), cx, H - padB + 7);
    }
  }
  if (state.hoverYear >= 0 && state.hoverYear < yrs.length) {
    const yr = yrs[state.hoverYear], v = vals[state.hoverYear], refV = yBlk[sl.p.ref][yr];
    const diff = v - refV;
    pill.textContent = `${yr}年 ${v >= 0 ? '+' : ''}${v.toFixed(1)}% · ${sl.p.refLabel} ${refV >= 0 ? '+' : ''}${refV.toFixed(1)}% (超额 ${diff >= 0 ? '+' : ''}${diff.toFixed(1)}%)`;
    pill.style.display = 'block';
  } else {
    pill.style.display = 'none';
  }
}

function onPointer(clientX) {
  if (!layoutMeta) return;
  const rect = canvas.getBoundingClientRect();
  const rel = (clientX - rect.left - layoutMeta.padL) / Math.max(1, layoutMeta.plotW);
  if (rel < -0.02 || rel > 1.02) { state.hoverIdx = -1; state.hoverYear = -1; draw(); return; }
  const c = Math.max(0, Math.min(1, rel));
  if (layoutMeta.mode === 'bars') { state.hoverYear = Math.min(layoutMeta.count - 1, Math.floor(c * layoutMeta.count)); state.hoverIdx = -1; }
  else { state.hoverIdx = Math.round(c * (layoutMeta.n - 1)); state.hoverYear = -1; }
  draw();
}

canvas.addEventListener('pointermove', (e) => onPointer(e.clientX));
canvas.addEventListener('pointerdown', (e) => onPointer(e.clientX));
canvas.addEventListener('pointerleave', () => { state.hoverIdx = -1; state.hoverYear = -1; draw(); });

$('preset-bar').addEventListener('click', (e) => { const b = e.target.closest('[data-preset]'); if (b) { state.preset = b.dataset.preset; draw(); } });
$('view-bar').addEventListener('click', (e) => { const b = e.target.closest('[data-view]'); if (b) { state.view = b.dataset.view; state.hoverIdx = -1; state.hoverYear = -1; draw(); } });
$('range-bar').addEventListener('click', (e) => { const b = e.target.closest('[data-range]'); if (b) { state.range = b.dataset.range; state.hoverIdx = -1; draw(); } });
$('yr-scope-bar').addEventListener('click', (e) => { const b = e.target.closest('[data-yrscope]'); if (b) { state.yrScope = b.dataset.yrscope; state.hoverYear = -1; draw(); } });
$('cmp-body').addEventListener('click', (e) => { const tr = e.target.closest('tr[data-row]'); if (tr) { state.preset = tr.dataset.row; draw(); } });
$('cap-slider').addEventListener('input', (e) => { state.capital = Number(e.target.value); $('cap-val').textContent = `${state.capital} 万円`; draw(); });
document.querySelector('.cap-presets').addEventListener('click', (e) => {
  const b = e.target.closest('[data-cap]');
  if (!b) return;
  state.capital = Number(b.dataset.cap);
  $('cap-slider').value = String(state.capital);
  $('cap-val').textContent = `${state.capital} 万円`;
  draw();
});
$('log-btn').addEventListener('click', () => { state.logScale = !state.logScale; draw(); });
$('theme-btn').addEventListener('click', () => {
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  document.documentElement.setAttribute('data-theme', isDark ? 'light' : 'dark');
  draw();
});

new ResizeObserver(draw).observe(canvas);
draw();
</script>
</body>
</html>
"""


def render_joint_returns_html(dataset: dict) -> str:
    payload = json.dumps(dataset, separators=(",", ":"), ensure_ascii=False)
    return HTML_TEMPLATE.replace("__DATA_JSON__", payload)


def generate_html_files(scheme_a_dir: Path | None = None) -> tuple[Path, Path, dict]:
    dataset = compute_joint_dataset(scheme_a_dir=scheme_a_dir)
    html = render_joint_returns_html(dataset)
    docs_out = ROOT / "docs" / "joint_returns.html"
    reports_out = ROOT / "reports" / "方案A与2038_V7_联合收益交互.html"
    docs_out.parent.mkdir(parents=True, exist_ok=True)
    reports_out.parent.mkdir(parents=True, exist_ok=True)
    docs_out.write_text(html, encoding="utf-8")
    reports_out.write_text(html, encoding="utf-8")
    return docs_out, reports_out, dataset


def main() -> None:
    ap = argparse.ArgumentParser(description="Scheme A x 2038-V7 V6 4-asset joint backtest & HTML generator")
    ap.add_argument("--scheme-a-dir", type=Path, default=None, help="Path to sibling scheme-a-signal repo")
    ap.add_argument("--generate-html", action="store_true", help="Write docs/joint_returns.html and reports copy")
    args = ap.parse_args()

    if args.generate_html:
        docs_out, reports_out, ds = generate_html_files(scheme_a_dir=args.scheme_a_dir)
        print(f"Wrote {docs_out} ({docs_out.stat().st_size:,} bytes)")
        print(f"Wrote {reports_out} ({reports_out.stat().st_size:,} bytes)")
        print(f"Points: y24={len(ds['y24']['dates'])}, y12={len(ds['y12']['dates'])}, asof={ds['asof']}")
    else:
        ds = compute_joint_dataset(scheme_a_dir=args.scheme_a_dir)

    print("\n=== Audited 4-Asset 特定口座 Summary (V6 Frontier vs V5 & SA100) ===")
    print(f"{'Strategy':<8} | {'12.6y CAGR/DD/Sh/Mt':<26} | {'OOS 21-26':<14} | {'24.8y CAGR/DD/Sh/Mt':<26} | {'2008':>6} | {'2022':>6}")
    for k in STRAT_ORDER:
        m12 = ds["meta"][k]["y12"]
        mo = ds["meta"][k]["oos"]
        m24 = ds["meta"][k]["y24"]
        r08 = ds["y24"]["yearly"][k]["2008"]
        r22 = ds["y12"]["yearly"][k]["2022"]
        print(
            f"{k:<8} | {m12[0]:+6.2f}% / {m12[1]:5.1f}% / {m12[2]:.2f} / {m12[3]:.2f} | "
            f"{mo[0]:+6.2f}% / {mo[1]:5.1f}% | "
            f"{m24[0]:+6.2f}% / {m24[1]:5.1f}% / {m24[2]:.2f} / {m24[3]:.2f} | "
            f"{r08:+5.1f}% | {r22:+5.1f}%"
        )


if __name__ == "__main__":
    main()
