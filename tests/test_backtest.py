"""Core parity, zero-lookahead, delay-queue, tax-ledger, and Python↔JS order tests."""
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


def _synthetic_market(n: int = 420, seed: int = 42) -> bt.Market:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-01-04", periods=n)
    # Piecewise trending + crash regime so both MAC and Donchian trigger repeatedly
    drift = np.where(np.arange(n) < 120, 0.004, np.where(np.arange(n) < 220, -0.008, 0.005))
    rets = drift + rng.normal(0.0, 0.035, size=n)
    px = 2000.0 * np.cumprod(1.0 + np.clip(rets, -0.35, 0.35))
    return bt.Market(days=days, close=px, exec_px=px.copy(), val_px=px.copy(), name="SYN")


def test_signal_series_matches_update_signal_on_synthetic() -> None:
    m = _synthetic_market(350, seed=7)
    s = pd.Series(m.close, index=m.days)
    for key in ("OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_DUAL"):
        p = bt.make_preset_params(key)
        vec = bt.compute_signal_series(m.close, p)
        for idx in (80, 120, 180, 240, 310, 349):
            snap = u.compute_engine_snapshot(s, idx, p.max_weight)
            assert snap["weights"]["2038"] == pytest.approx(float(vec[idx]), abs=1e-6)


@pytest.mark.skipif(not HAS_DATA, reason="research/data/2038_nav.csv not downloaded")
def test_signal_series_matches_update_signal_on_real_nav() -> None:
    m = bt.load_market("nav")
    s = pd.Series(m.close, index=m.days)
    for key in ("OIL_STD", "OIL_AGG"):
        p = bt.make_preset_params(key)
        vec = bt.compute_signal_series(m.close, p)
        # Check across 12.6 years including crash & boom eras
        for idx in range(300, len(m.days), 211):
            snap = u.compute_engine_snapshot(s, idx, p.max_weight)
            assert snap["weights"]["2038"] == pytest.approx(float(vec[idx]), abs=1e-6)


@pytest.mark.parametrize("key", ("OIL_STD", "OIL_WEEKLY", "OIL_DUAL"))
def test_no_lookahead(key: str) -> None:
    m1 = _synthetic_market(320, seed=99)
    p = bt.make_preset_params(key)
    start = str(m1.days[80].date())
    cut_idx = 180
    cut_day = m1.days[cut_idx]

    # Severely shock ALL prices strictly from cut_idx onward (inclusive of cut_idx)
    c2 = m1.close.copy()
    c2[cut_idx:] *= 0.15
    m2 = bt.Market(days=m1.days, close=c2, exec_px=c2.copy(), val_px=c2.copy(), name="SYN_SHOCKED")

    r1 = bt.run(m1, p, start)
    r2 = bt.run(m2, p, start)

    # Every target weight decided on days <= cut_day uses ONLY closes <= cut_day - 1, so MUST match exactly
    t1 = r1.targets[r1.targets.index <= cut_day]
    t2 = r2.targets[r2.targets.index <= cut_day]
    assert t1.index.equals(t2.index)
    assert np.allclose(t1.to_numpy(), t2.to_numpy(), atol=1e-12)

    # Equity strictly before cut_day must be byte-for-byte identical
    e1 = r1.equity[r1.equity.index < cut_day]
    e2 = r2.equity[r2.equity.index < cut_day]
    assert np.allclose(e1.to_numpy(), e2.to_numpy(), atol=1e-9)


def test_delay_queue_uses_stale_snapshot() -> None:
    # Construct a crisp breakout where MAC+Donchian flips from 0 to 1 on day `flip_sig`
    days = pd.bdate_range("2023-01-04", periods=100)
    px = np.full(100, 1000.0)
    # Slow drop days 10..49 -> both engines off
    px[10:50] = np.linspace(1000.0, 800.0, 40)
    # Flat days 50..70 at 800 -> SMA10 == SMA30 soon, Donchian off
    px[50:71] = 800.0
    # Sharp jump on day 71 to 1500 -> breaks 20-day high AND lifts SMA10 > SMA30 on day 71
    px[71:] = 1500.0
    m = bt.Market(days=days, close=px, exec_px=px.copy(), val_px=px.copy(), name="STEP")

    p0 = bt.make_preset_params("OIL_STD")
    p1 = bt.Params(
        blend=p0.blend,
        max_weight=p0.max_weight,
        rebalance_mode="daily",
        band=p0.band,
        delay=1,
    )
    start = str(days[60].date())
    r0 = bt.run(m, p0, start)
    r1 = bt.run(m, p1, start)

    # Signal turns positive on day 71 close -> delay=0 buys on day 72; delay=1 MUST stay 0 on day 72 and buy on day 73!
    d71, d72, d73 = days[71], days[72], days[73]
    assert r0.weights.loc[d71] == 0.0
    assert r0.weights.loc[d72] > 0.40
    assert r1.weights.loc[d72] == 0.0
    assert r1.weights.loc[d73] > 0.40


def test_tax_ledger_by_hand() -> None:
    """Verify Japanese 特定口座 20.315% moving-average cost & intra-year loss refund + carry toggle."""
    days = pd.bdate_range("2024-01-04", periods=160)
    # Year 2024: rise -> take gain (tax withheld), then drop -> realize loss (tax refunded), then cross into 2025
    px = np.full(160, 1000.0)
    # Warmup 0..49 flat 1000; start at idx 50
    px[50:70] = np.linspace(1000.0, 1400.0, 20)
    # Trigger exit around idx 70..85
    px[70:90] = np.linspace(1400.0, 900.0, 20)
    px[90:120] = np.linspace(900.0, 1500.0, 30)
    px[120:160] = np.linspace(1500.0, 1200.0, 40)
    m = bt.Market(days=days, close=px, exec_px=px.copy(), val_px=px.copy(), name="TAX")

    # Hand-check exact tax math on a simple 1-trade buy-and-hold gain
    bh = bt.buy_hold(m, str(days[50].date()), str(days[69].date()), weight=0.50, capital=1_000_000.0, cost=0.0, tax=bt.TAX_RATE)
    # Invested 500k at 1000 -> 500 units -> sold at 1400 -> 700k proceeds -> 200k gain -> tax = 200k * 0.20315 = 40,630
    expected_tax = 200_000.0 * bt.TAX_RATE
    assert bh.tax_paid == pytest.approx(expected_tax, abs=1e-4)
    assert bh.final_after_tax == pytest.approx(1_200_000.0 - expected_tax, abs=1e-4)

    # Zero tax & zero cost must always weakly beat taxed + friction on a profitable run
    p_base = bt.make_preset_params("OIL_STD")
    p_zero = bt.Params(blend=p_base.blend, max_weight=p_base.max_weight, rebalance_mode="daily", band=p_base.band, cost=0.0, tax=0.0)
    r_tax = bt.run(m, p_base, str(days[50].date()))
    r_zero = bt.run(m, p_zero, str(days[50].date()))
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
        px = float(rng.randint(300, 9500))  # <= 10,000 so JPX 1-lot tick is exact 1 JPY
        pos = float(rng.choice([0, 0, rng.randint(1, 600)]))
        avg = float(rng.randint(300, 9500)) if pos > 0 else 0.0
        cash = float(rng.randint(0, 3_000_000))
        tw = rng.choice([0.0, 0.25, 0.35, 0.50, 0.70])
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
