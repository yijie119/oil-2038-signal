"""Core V2 parity, zero-lookahead, delay-queue, tax-ledger, and Python↔JS order tests."""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "scripts")]

import backtest as bt  # noqa: E402
import update_signal as u  # noqa: E402

DATA_DIR = ROOT / "research" / "data"
HAS_DATA = (DATA_DIR / "2038_nav.csv").exists()


def _synthetic_market(n: int = 460, seed: int = 42) -> bt.Market:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-06-01", periods=n)
    # Multi-regime synthetic oil cycle: bear -> base -> Wave 3 breakout -> pullback -> Wave 5 surge -> crash
    t = np.arange(n)
    drift = np.where(
        t < 90, -0.004,
        np.where(t < 150, 0.002,
        np.where(t < 260, 0.005,
        np.where(t < 310, -0.003,
        np.where(t < 390, 0.006, -0.007))))
    )
    rets = drift + rng.normal(0.0, 0.028, size=n)
    px = 2000.0 * np.cumprod(1.0 + np.clip(rets, -0.35, 0.35))
    return bt.Market(days=days, close=px, exec_px=px.copy(), val_px=px.copy(), name="SYN")


def test_signal_series_matches_update_signal_on_synthetic() -> None:
    m = _synthetic_market(480, seed=7)
    s = pd.Series(m.close, index=m.days)
    for key in ("OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER"):
        p = bt.make_preset_params(key)
        vec = bt.compute_signal_series(m.close, p)
        strict_and = (key == "OIL_SNIPER")
        for idx in (210, 260, 310, 360, 410, 479):
            snap = u.compute_engine_snapshot(s, idx, p.max_weight, strict_and=strict_and)
            assert snap["weights"]["2038"] == pytest.approx(float(vec[idx]), abs=1e-6)
            assert 0.0 <= snap["weights"]["2038"] <= p.max_weight + 1e-9


@pytest.mark.skipif(not HAS_DATA, reason="research/data/2038_nav.csv not downloaded")
def test_signal_series_matches_update_signal_on_real_nav() -> None:
    m = bt.load_market("nav")
    s = pd.Series(m.close, index=m.days)
    for key in ("OIL_STD", "OIL_AGG", "OIL_SNIPER"):
        p = bt.make_preset_params(key)
        vec = bt.compute_signal_series(m.close, p)
        assert float(vec.max()) <= p.max_weight + 1e-12
        strict_and = (key == "OIL_SNIPER")
        # Include regular strides PLUS specific high-altitude / climax dates (2022-03 & 2026-03)
        check_indices = list(range(300, len(m.days), 211))
        for special in ("2022-03-08", "2022-06-08", "2026-03-10", "2026-10-15"):
            pos = int(m.days.searchsorted(pd.Timestamp(special)))
            if 220 <= pos < len(m.days):
                check_indices.append(pos)
        for idx in sorted(set(check_indices)):
            snap = u.compute_engine_snapshot(s, idx, p.max_weight, strict_and=strict_and)
            assert snap["weights"]["2038"] == pytest.approx(float(vec[idx]), abs=1e-6)


def test_v3_three_phase_sizing_and_strict_cap_invariant() -> None:
    """Verify V3 transitions cleanly through Phase 1 (1.0x), Phase 2 (>1.75x SMA200 -> 0.70x),
    Phase 3 (>1.35x SMA60 -> 0.50x + L5 exit), and NEVER exceeds max_weight."""
    n = 320
    days = pd.bdate_range("2022-01-04", periods=n)
    px = np.full(n, 1000.0)
    px[0:100] = 600.0        # deep prior trough so HL(40/100) is True later
    px[100:210] = 950.0      # calm base so SMA200 ~ 780, SMA60 = 950
    px[210:230] = 1050.0     # Phase 1 breakout (> 950): 1050/SMA60 ~ 1.09 (<1.35), 1050/SMA200 ~ 1.32 (<1.75) -> 1.00x
    px[230:260] = 1520.0     # Parabolic jump > 1.35*SMA60 -> Phase 3 (0.50x + L5)
    # Slow steady climb from 260..299 where Close/SMA60 cools < 1.35 while Close/SMA200 > 1.75 -> Phase 2 (0.70x)
    px[260:300] = np.linspace(1540.0, 2280.0, 40)
    px[300:] = 1500.0        # sharp breakdown < L10 -> exit to 0.0
    p = bt.make_preset_params("OIL_STD")
    vec = bt.compute_signal_series(px, p)

    assert float(vec.max()) <= p.max_weight + 1e-12
    assert vec[215] == pytest.approx(0.50, abs=1e-6)       # Phase 1: 1.00 * 50% = 50%
    assert vec[232] == pytest.approx(0.25, abs=1e-6)       # Phase 3: 0.50 * 50% = 25%
    assert vec[295] == pytest.approx(0.35, abs=1e-6)       # Phase 2: 0.70 * 50% = 35%
    assert vec[305] == pytest.approx(0.0, abs=1e-6)        # Exited cleanly to 0%


@pytest.mark.parametrize("key", ("OIL_STD", "OIL_WEEKLY", "OIL_SNIPER"))
def test_no_lookahead(key: str) -> None:
    m1 = _synthetic_market(480, seed=99)
    p = bt.make_preset_params(key)
    start = str(m1.days[210].date())
    cut_idx = 310
    cut_day = m1.days[cut_idx]

    c2 = m1.close.copy()
    c2[cut_idx:] *= 0.15
    m2 = bt.Market(days=m1.days, close=c2, exec_px=c2.copy(), val_px=c2.copy(), name="SYN_SHOCKED")

    r1 = bt.run(m1, p, start)
    r2 = bt.run(m2, p, start)

    t1 = r1.targets[r1.targets.index <= cut_day]
    t2 = r2.targets[r2.targets.index <= cut_day]
    assert t1.index.equals(t2.index)
    assert np.allclose(t1.to_numpy(), t2.to_numpy(), atol=1e-12)

    e1 = r1.equity[r1.equity.index < cut_day]
    e2 = r2.equity[r2.equity.index < cut_day]
    assert np.allclose(e1.to_numpy(), e2.to_numpy(), atol=1e-9)


def test_delay_queue_uses_stale_snapshot() -> None:
    # Construct a clean Wave-3 breakout on day 240 after 200d warmup where HL(40/100) and SMA(20>60) are True:
    n = 270
    days = pd.bdate_range("2023-01-04", periods=n)
    px = np.full(n, 1000.0)
    px[0:140] = 600.0
    px[140:180] = 850.0
    px[180:240] = 1020.0
    px[205] = 1100.0
    px[210] = 950.0       # breaks 10d low -> cleanly exits to 0% before start=day 220
    px[211:240] = 1020.0  # stays <= 1100 (40d high) so 0% through day 239; HL & SMA20>SMA60 both True
    px[240:] = 1200.0     # crisp breakout > 1100 (below 1.35*SMA60 & 1.75*SMA200 -> Phase 1 full 50%)
    m = bt.Market(days=days, close=px, exec_px=px.copy(), val_px=px.copy(), name="STEP_V3")

    p0 = bt.make_preset_params("OIL_STD")
    p1 = bt.Params(
        blend=p0.blend,
        max_weight=p0.max_weight,
        rebalance_mode="daily",
        band=p0.band,
        delay=1,
    )
    start = str(days[220].date())
    r0 = bt.run(m, p0, start)
    r1 = bt.run(m, p1, start)

    d240, d241, d242 = days[240], days[241], days[242]
    assert r0.weights.loc[d240] == 0.0
    assert r0.weights.loc[d241] > 0.40
    assert r1.weights.loc[d241] == 0.0
    assert r1.weights.loc[d242] > 0.40


def test_tax_ledger_by_hand() -> None:
    """Verify Japanese 特定口座 20.315% moving-average cost & zero-tax monotonicity."""
    m = _synthetic_market(360, seed=12)
    # Hand-check exact tax math on a 1-trade buy-and-hold gain
    days = pd.bdate_range("2024-01-04", periods=80)
    px = np.linspace(1000.0, 1400.0, 80)
    m_lin = bt.Market(days=days, close=px, exec_px=px.copy(), val_px=px.copy(), name="LIN")
    bh = bt.buy_hold(m_lin, str(days[0].date()), str(days[-1].date()), weight=0.50, capital=1_000_000.0, cost=0.0, tax=bt.TAX_RATE)
    expected_tax = 200_000.0 * bt.TAX_RATE
    assert bh.tax_paid == pytest.approx(expected_tax, abs=1e-4)
    assert bh.final_after_tax == pytest.approx(1_200_000.0 - expected_tax, abs=1e-4)

    p_base = bt.make_preset_params("OIL_STD")
    p_zero = bt.Params(blend=p_base.blend, max_weight=p_base.max_weight, rebalance_mode="daily", band=p_base.band, cost=0.0, tax=0.0)
    r_tax = bt.run(m, p_base, str(m.days[210].date()))
    r_zero = bt.run(m, p_zero, str(m.days[210].date()))
    assert r_zero.final_after_tax >= r_tax.final_after_tax


@pytest.mark.skipif(not HAS_DATA, reason="research/data/2038_nav.csv not downloaded")
def test_carry_and_zero_cost_monotonicity_real() -> None:
    m = bt.load_market("nav")
    p_std = bt.make_preset_params("OIL_STD")
    p_carry = bt.Params(blend=p_std.blend, max_weight=p_std.max_weight, rebalance_mode="daily", band=p_std.band, carry=True)
    p_zero = bt.Params(blend=p_std.blend, max_weight=p_std.max_weight, rebalance_mode="daily", band=p_std.band, cost=0.0, tax=0.0)
    r_std = bt.run(m, p_std, "2014-06-02", "2026-12-24")
    r_carry = bt.run(m, p_carry, "2014-06-02", "2026-12-24")
    r_zero = bt.run(m, p_zero, "2014-06-02", "2026-12-24")
    assert r_carry.final_after_tax >= r_std.final_after_tax
    assert r_zero.final_after_tax > r_carry.final_after_tax


def test_orders_match_web_page() -> None:
    """Parity test: Python `backtest.plan_single_asset` == JS `docs/logic.js` `planOrders` across 1,000 random states."""
    rng = random.Random(2038)
    cases = []
    for _ in range(1000):
        px = float(rng.randint(300, 9500))
        pos = float(rng.choice([0, 0, rng.randint(1, 600)]))
        avg = float(rng.randint(300, 9500)) if pos > 0 else 0.0
        cash = float(rng.randint(0, 3_000_000))
        tw = rng.choice([0.0, 0.25, 0.35, 0.50, 0.60, 0.70])
        is_init = (pos == 0) and rng.choice([True, False])
        if cash == 0 and pos == 0:
            cash = 100_000.0
        cases.append({"px": px, "pos": pos, "avg": avg, "cash": cash, "tw": tw, "is_init": is_init})

    js_script = f"""
    const L = require({json.dumps(str(ROOT / 'docs' / 'logic.js'))});
    const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
    const meta = {{ "2038": {{ lot: 1 }} }};
    const out = cases.map(c => {{
      const res = L.planOrders(
        meta, ["2038"], {{ "2038": c.tw }}, {{ "2038": c.px }},
        {{ "2038": c.pos }}, {{ "2038": c.avg }}, c.cash, c.is_init, 0.0, 0
      );
      const sell = res.sellOrders.reduce((s, o) => s + o.shares, 0);
      const buy = res.buyOrders.reduce((s, o) => s + o.shares, 0);
      return [sell, buy];
    }});
    process.stdout.write(JSON.stringify(out));
    """
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
    )
    js_out = json.loads(proc.stdout)

    mismatches = []
    for i, (c, (js_sell, js_buy)) in enumerate(zip(cases, js_out)):
        def tax_of(sell_u: float, avg=c["avg"], px=c["px"]) -> float:
            if avg <= 0:
                return 0.0
            pnl = sell_u * (px - avg)
            return bt.TAX_RATE * pnl if pnl > 0 else 0.0

        py_sell, py_buy = bt.plan_single_asset(
            target_w=c["tw"],
            pos=c["pos"],
            px=c["px"],
            cash=c["cash"],
            tax_of=tax_of,
            band=0.08,
            cost=0.0,
            lot=1,
            is_init=c["is_init"],
        )
        if int(round(py_sell)) != js_sell or int(round(py_buy)) != js_buy:
            mismatches.append((i, c, (py_sell, py_buy), (js_sell, js_buy)))

    assert not mismatches, f"Found {len(mismatches)} Python↔JS order mismatches, first: {mismatches[0]}"
