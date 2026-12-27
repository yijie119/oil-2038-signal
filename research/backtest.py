"""Causal, tax-aware backtest engine for 2038.T (NEXT NOTES Dubai Crude Oil Futures Double Bull ETN)
in a Japanese 特定口座（源泉徴収あり）.

Timing (strictly zero lookahead):
  - Signal on Tokyo trading day `t` uses ONLY prices up to and including `t - 1`.
  - Default execution fills at `exec_px[t]` (official Nomura NAV[t] on day `t`, or optional
    morning-open proxy / real 2038.T Open on live overlap).
  - Account is valued daily on `val_px[t]` (after day `t`'s trades, if any).
  - Delayed execution (`delay > 0`) snapshots the target decided on day `t` (using <= t-1)
    and executes that exact target on day `t + delay`.

Tax accounting (特定口座 源泉徴収あり):
  - 20.315% on calendar-year net realized gain, moving-average cost basis (移動平均法).
  - Realized losses within the same calendar year refund previously withheld tax of that year.
  - By default (`carry=False`) net annual losses are NOT carried forward (requires 確定申告);
    `carry=True` models 3-year 繰越控除.
  - Terminal liquidation tax is deducted at the end of the backtest so after-tax CAGR is fair.
  - Cash earns 0% (JPY brokerage cash); 2038 ETN pays no dividends; management fee (0.80%/yr)
    is already deducted inside official Nomura NAV and market prices.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
TAX_RATE = 0.20315
TRADING_DAYS_PER_YEAR = 245.0


@dataclass(frozen=True)
class Params:
    # Signal definition
    # Supported signal_type:
    #   - "wave_donchian" : V2 Cyclical Wave-3/Wave-5 breakout with structural gate ("hl" | "sma_cross" | "hl_and_sma")
    #                       and optional Wave-5 parabolic climax exit tightening
    #   - "mac"           : SMA(fast_window) > SMA(slow_window) -> 1 else 0
    #   - "donchian"      : Stateful Turtle channel breakout (enter on > high(enter_window), exit on < low(exit_window))
    #   - "comp"          : mean(R_h for h in horizons) > 0 -> 1 else 0
    #   - "vote"          : mean(R_h > 0 for h in horizons) in [0, 1]
    #   - "sma"           : Close > SMA(ma_window) -> 1 else 0
    #   - "sma_vote"      : mean(Close > SMA(w) for w in ma_windows) in [0, 1]
    #   - "comp_ma"       : (mean(R_h) > 0) and (Close > SMA(ma_window)) -> 1 else 0
    signal_type: str = "wave_donchian"
    fast_window: int = 10
    slow_window: int = 30
    enter_window: int = 40
    exit_window: int = 10
    gate_type: str = "none"            # "none" | "hl" | "sma_cross" | "hl_and_sma"
    hl_recent: int = 40                # recent trough window for Higher-Low structure
    hl_prior: int = 100                # prior trough window immediately preceding hl_recent
    gate_fast: int = 20                # fast SMA for macro trend gate
    gate_slow: int = 100               # V6/V7 aligned 100d macro cycle horizon (matches hl_prior=100)
    climax_ma: int = 60                # SMA baseline for Wave-5 parabolic climax check
    climax_mult: float | None = 1.35   # Phase 3 hard ceiling: Close > SMA(climax_ma) * min(climax_mult, 1 + z*RV)
    climax_rv_window: int = 60         # realized vol window matching climax_ma (pct_change std * sqrt(252))
    climax_rv_z: float | None = 0.65   # V4 Brownian-scaled slope (~2.3σ); None recovers V3 fixed climax_mult
    climax_rv_floor: float = 0.25      # protective RV floor preventing ultra-low-vol whipsaw
    climax_exit: int = 5               # tight exit window during Wave-5 parabolic climax
    climax_scale: float = 0.50         # Phase-3 parabolic half-harvest multiplier (1.0 = V2 exit-only)
    super_climax_mult: float | None = 1.60  # V5 Phase 4: war-spike blow-off (Close > SMA(climax_ma) * 1.60)
    super_climax_scale: float = 0.25   # V5 Phase-4 quarter-runner lock (75% locked in JPY cash; None recovers V4)
    cycle_ma: int = 200                # long-cycle SMA baseline for oil super-cycle altitude
    cycle_lo: float | None = 1.00      # V7 symmetric lower envelope: Close < SMA(cycle_ma) * cycle_lo -> lo_scale probe
    lo_scale: float = 0.70             # V7 sub-SMA200 Wave-1 bear-rally probe multiplier (reuses hi_scale=0.70)
    cycle_hi: float | None = 1.75      # Phase 2 upper envelope: Close > SMA(cycle_ma) * cycle_hi -> hi_scale taper
    hi_scale: float = 0.70             # Phase-2 late-cycle altitude taper multiplier (1.0 = disabled)
    horizons: tuple[int, ...] = (21, 63, 126)
    ma_window: int = 100
    ma_windows: tuple[int, ...] = (20, 60, 120)
    blend: tuple["Params", ...] = ()   # equal-weight ensemble of sub-Params (each evaluated independently)

    # Position sizing / risk cap
    max_weight: float = 0.50           # hard cap on 2038 allocation (keeps >= 1 - max_weight cash tail buffer)
    vol_target: float | None = None    # optional annualized portfolio vol target; None => fixed max_weight
    vol_windows: tuple[int, ...] = (20, 60)
    vol_floor: float = 0.20

    # Rebalance cadence & slicing
    # "daily" (event-driven daily check, trades only on signal change / drift >= band)
    # "weekly_risk_gtc" (V7 weekly Monday entry/add + immediate daily risk-off trim & L10/L5 stop)
    # "weekly_gtc" (V5 weekly entry/trim + immediate daily L10/L5 hard stop only)
    # "weekly_full" | "weekly_2slice" | "weekly_4slice" | "dual_slice" | "monthly"
    rebalance_mode: str = "daily"
    tranche_days: tuple[int, ...] = (1, 11)
    week_offset: int = 0               # 0..4 trading day index within ISO week for weekly modes

    # Execution & tax
    band: float = 0.08                 # no-trade drift band (still forces full exit at 0 and fresh entry)
    cost: float = 0.0010               # per-side friction (0.10% default for oil ETN spread + slippage)
    tax: float = TAX_RATE
    carry: bool = False                # 3-year loss carryforward (繰越控除)
    delay: int = 0                     # execute this many Tokyo trading days late
    lot: int = 0                       # 0 => fractional units; 1 => integer 1-unit lot rounding


def make_preset_params(key: str) -> Params:
    """Canonical V7 strategy presets (plus V6/V5/V4/V3/V2/V1 legacy benchmarks) used across research, signal, flowcharts, and PWA."""
    wave_hl = Params(
        signal_type="wave_donchian",
        gate_type="hl",
        hl_recent=40,
        hl_prior=100,
        enter_window=40,
        exit_window=10,
        climax_ma=60,
        climax_mult=1.35,
        climax_rv_window=60,
        climax_rv_z=0.65,
        climax_rv_floor=0.25,
        climax_exit=5,
        climax_scale=0.50,
        super_climax_mult=1.60,
        super_climax_scale=0.25,
        cycle_ma=200,
        cycle_lo=1.00,
        lo_scale=0.70,
        cycle_hi=1.75,
        hi_scale=0.70,
        max_weight=1.0,
    )
    wave_ma = Params(
        signal_type="wave_donchian",
        gate_type="sma_cross",
        gate_fast=20,
        gate_slow=100,
        enter_window=40,
        exit_window=10,
        climax_ma=60,
        climax_mult=1.35,
        climax_rv_window=60,
        climax_rv_z=0.65,
        climax_rv_floor=0.25,
        climax_exit=5,
        climax_scale=0.50,
        super_climax_mult=1.60,
        super_climax_scale=0.25,
        cycle_ma=200,
        cycle_lo=1.00,
        lo_scale=0.70,
        cycle_hi=1.75,
        hi_scale=0.70,
        max_weight=1.0,
    )

    if key == "OIL_STD":
        # V7 Balanced primary: aligned 100d dual-engine + symmetric SMA200 envelope + 4-phase harvest, max 50% cap
        return Params(
            blend=(replace(wave_hl, max_weight=0.50), replace(wave_ma, max_weight=0.50)),
            max_weight=0.50,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "OIL_AGG":
        # V7 Aggressive satellite: same V7 symmetric envelope + 4-phase dual engine, max 70% cap
        return Params(
            blend=(replace(wave_hl, max_weight=0.70), replace(wave_ma, max_weight=0.70)),
            max_weight=0.70,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "OIL_WEEKLY":
        # V7 Weekly-Entry + Daily Risk-Off Guard (周一入场/加仓 + 日度全风控锁利与 L10/L5 逆指値止损)
        return Params(
            blend=(replace(wave_hl, max_weight=0.50), replace(wave_ma, max_weight=0.50)),
            max_weight=0.50,
            rebalance_mode="weekly_risk_gtc",
            week_offset=0,
            band=0.08,
        )
    if key == "OIL_SNIPER":
        # V7 High-conviction Sniper: strict intersection (HL(40/100) AND SMA(20>100)) + V7 symmetric envelope, 60% cap
        return Params(
            signal_type="wave_donchian",
            gate_type="hl_and_sma",
            hl_recent=40,
            hl_prior=100,
            gate_fast=20,
            gate_slow=100,
            enter_window=40,
            exit_window=10,
            climax_ma=60,
            climax_mult=1.35,
            climax_rv_window=60,
            climax_rv_z=0.65,
            climax_rv_floor=0.25,
            climax_exit=5,
            climax_scale=0.50,
            super_climax_mult=1.60,
            super_climax_scale=0.25,
            cycle_ma=200,
            cycle_lo=1.00,
            lo_scale=0.70,
            cycle_hi=1.75,
            hi_scale=0.70,
            max_weight=0.60,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "V6_STD":
        # Iteration-1 V6 benchmark (aligned SMA 20>100 macro horizon, before V7 lower SMA200 envelope)
        v6_hl = replace(wave_hl, cycle_lo=None, max_weight=0.50)
        v6_ma = replace(wave_ma, cycle_lo=None, max_weight=0.50)
        return Params(
            blend=(v6_hl, v6_ma),
            max_weight=0.50,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "V5_STD":
        # Legacy V5 benchmark (SMA 20>60 + Phase-4 Super-Climax 1.60x->0.25x, before V6/V7)
        v5_hl = replace(wave_hl, cycle_lo=None, max_weight=0.50)
        v5_ma = replace(wave_ma, gate_slow=60, cycle_lo=None, max_weight=0.50)
        return Params(
            blend=(v5_hl, v5_ma),
            max_weight=0.50,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "V5_WEEKLY":
        # Legacy V5 Weekly GTC (Monday entry/trim + mid-week 0% stop only, SMA 20>60)
        v5_hl = replace(wave_hl, cycle_lo=None, max_weight=0.50)
        v5_ma = replace(wave_ma, gate_slow=60, cycle_lo=None, max_weight=0.50)
        return Params(
            blend=(v5_hl, v5_ma),
            max_weight=0.50,
            rebalance_mode="weekly_gtc",
            week_offset=0,
            band=0.08,
        )
    if key == "V4_STD":
        # Legacy V4 baseline (SMA 20>60, volatility-adaptive 3-phase without Phase-4 Super-Climax)
        v4_hl = replace(wave_hl, super_climax_mult=None, cycle_lo=None, max_weight=0.50)
        v4_ma = replace(wave_ma, gate_slow=60, super_climax_mult=None, cycle_lo=None, max_weight=0.50)
        return Params(
            blend=(v4_hl, v4_ma),
            max_weight=0.50,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "V4_WEEKLY":
        # Legacy V4 pure weekly (Monday-only without daily GTC hard stop)
        v4_hl = replace(wave_hl, super_climax_mult=None, cycle_lo=None, max_weight=0.50)
        v4_ma = replace(wave_ma, gate_slow=60, super_climax_mult=None, cycle_lo=None, max_weight=0.50)
        return Params(
            blend=(v4_hl, v4_ma),
            max_weight=0.50,
            rebalance_mode="weekly_full",
            week_offset=0,
            band=0.08,
        )
    if key == "V3_STD":
        # Legacy V3 baseline (SMA 20>60, fixed 1.35x SMA60 climax + 1.75x SMA200 altitude taper)
        v3_hl = replace(wave_hl, climax_rv_z=None, super_climax_mult=None, cycle_lo=None, max_weight=0.50)
        v3_ma = replace(wave_ma, gate_slow=60, climax_rv_z=None, super_climax_mult=None, cycle_lo=None, max_weight=0.50)
        return Params(
            blend=(v3_hl, v3_ma),
            max_weight=0.50,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "V2_STD":
        # Legacy V2 baseline (SMA 20>60, exit-only fixed 1.35x climax, no half-trim, no SMA200 altitude taper)
        v2_hl = replace(wave_hl, climax_rv_z=None, climax_scale=1.0, super_climax_mult=None, cycle_lo=None, cycle_hi=None, hi_scale=1.0, max_weight=0.50)
        v2_ma = replace(wave_ma, gate_slow=60, climax_rv_z=None, climax_scale=1.0, super_climax_mult=None, cycle_lo=None, cycle_hi=None, hi_scale=1.0, max_weight=0.50)
        return Params(
            blend=(v2_hl, v2_ma),
            max_weight=0.50,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "V1_STD":
        # Legacy V1 baseline for upgrade comparison: 50% MAC(10/30) + 50% Donchian(20/10), max 50% cap
        mac_10_30 = Params(signal_type="mac", fast_window=10, slow_window=30, max_weight=0.50)
        don_20_10 = Params(signal_type="donchian", enter_window=20, exit_window=10, max_weight=0.50)
        return Params(
            blend=(mac_10_30, don_20_10),
            max_weight=0.50,
            rebalance_mode="daily",
            band=0.08,
        )
    raise KeyError(f"Unknown preset key: {key}")


@dataclass
class Market:
    days: pd.DatetimeIndex
    close: np.ndarray      # signal close series (length N)
    exec_px: np.ndarray    # execution price on day t (length N)
    val_px: np.ndarray     # daily mark-to-market price on day t (length N)
    name: str = "2038_NAV"


def load_market(
    source: str = "nav",
    data_dir: Path = DATA_DIR,
    gap_proxy: bool = False,
) -> Market:
    """Load 2038 market series.

    source:
      - "nav": Official Nomura 2038 daily redemption NAV (2013-04-19 .. latest, 100% real, zero synthetic).
               If gap_proxy=True, estimates Tokyo morning Open execution using actual 2038.T Open gap
               where available (2025-04-30+) and 2x 1699.T overnight open gap for earlier dates.
      - "market": Pure live TSE 2038.T OHLC from Yahoo Finance (2025-04-30 .. latest),
                  signal = Close[t-1], exec_px = Open[t], val_px = Close[t].
      - "synthetic_long": Pre-2013 stress-test extension (2001 .. 2026) stitching calibrated 2x CL=F*USDJPY
                          (with conservative 6.8%/yr contango+fee drag) before 2013-04-19 onto official NAV.
    """
    if source == "market":
        df = pd.read_csv(data_dir / "2038.csv", parse_dates=["Date"], index_col="Date").sort_index()
        df = df.dropna(subset=["Open", "Close"])
        df = df[(df["Open"] > 0) & (df["Close"] > 0)]
        return Market(
            days=df.index,
            close=df["Close"].to_numpy(dtype=float),
            exec_px=df["Open"].to_numpy(dtype=float),
            val_px=df["Close"].to_numpy(dtype=float),
            name="2038.T_LIVE_OPEN",
        )

    nav_df = pd.read_csv(data_dir / "2038_nav.csv", parse_dates=["Date"], index_col="Date").sort_index()
    nav = nav_df["NAV"].astype(float).dropna()
    nav = nav[nav > 0]

    if source == "market_warm":
        # Official Nomura NAV prior to 2038.csv start (clean 200d warmup) + live TSE 2038.T Open/Close thereafter
        df = pd.read_csv(data_dir / "2038.csv", parse_dates=["Date"], index_col="Date").sort_index()
        df = df.dropna(subset=["Open", "Close"])
        df = df[(df["Open"] > 0) & (df["Close"] > 0)]
        pre_nav = nav[nav.index < df.index[0]]
        days = pre_nav.index.append(df.index)
        close = np.concatenate([pre_nav.to_numpy(dtype=float), df["Close"].to_numpy(dtype=float)])
        exec_px = np.concatenate([pre_nav.to_numpy(dtype=float), df["Open"].to_numpy(dtype=float)])
        val_px = np.concatenate([pre_nav.to_numpy(dtype=float), df["Close"].to_numpy(dtype=float)])
        return Market(days=days, close=close, exec_px=exec_px, val_px=val_px, name="2038.T_LIVE_WARM_OPEN")

    if source == "synthetic_long":
        n225 = pd.read_csv(data_dir / "N225.csv", parse_dates=["Date"], index_col="Date").sort_index()["Close"].dropna()
        clf = pd.read_csv(data_dir / "CLF.csv", parse_dates=["Date"], index_col="Date").sort_index()["Close"].dropna()
        fx = pd.read_csv(data_dir / "USDJPY.csv", parse_dates=["Date"], index_col="Date").sort_index()["Close"].dropna()
        pre_days = n225.index[(n225.index >= pd.Timestamp("2001-01-04")) & (n225.index < nav.index[0])]
        oil_jpy = (clf.reindex(pre_days.union(clf.index)).ffill() * fx.reindex(pre_days.union(fx.index)).ffill()).reindex(pre_days)
        r_1x = oil_jpy.pct_change().fillna(0.0).clip(-0.40, 0.40)
        r_2x = (2.0 * r_1x - (0.0080 + 0.06) / TRADING_DAYS_PER_YEAR).clip(-0.90, 2.0)
        syn = (1.0 + r_2x).cumprod()
        syn = syn / syn.iloc[-1] * float(nav.iloc[0])
        full = pd.concat([syn, nav])
        full = full[~full.index.duplicated(keep="last")].sort_index()
        arr = full.to_numpy(dtype=float)
        return Market(days=full.index, close=arr, exec_px=arr.copy(), val_px=arr.copy(), name="2038_SYN_2001_2026")

    days = nav.index
    close = nav.to_numpy(dtype=float)
    if not gap_proxy:
        return Market(days=days, close=close, exec_px=close.copy(), val_px=close.copy(), name="2038_NAV_CLOSE")

    prev_close = np.concatenate([[close[0]], close[:-1]])
    gap = np.zeros(len(days), dtype=float)

    e1699_path = data_dir / "1699.csv"
    if e1699_path.exists():
        e1699 = pd.read_csv(e1699_path, parse_dates=["Date"], index_col="Date").sort_index()
        g1699 = (e1699["Open"] / e1699["Close"].shift(1) - 1.0).reindex(days).fillna(0.0).clip(-0.25, 0.25)
        gap = np.clip(2.0 * g1699.to_numpy(dtype=float), -0.45, 0.45)

    yf2038_path = data_dir / "2038.csv"
    if yf2038_path.exists():
        e2038 = pd.read_csv(yf2038_path, parse_dates=["Date"], index_col="Date").sort_index()
        g2038 = (e2038["Open"] / e2038["Close"].shift(1) - 1.0).reindex(days)
        valid = g2038.notna() & (g2038.abs() < 0.50)
        gap = np.where(valid.to_numpy(), g2038.fillna(0.0).to_numpy(dtype=float), gap)

    morning = np.maximum(prev_close * (1.0 + gap), 1.0)
    morning[0] = close[0]
    return Market(days=days, close=close, exec_px=morning, val_px=close.copy(), name="2038_NAV_MORNING")


def required_warmup(p: Params) -> int:
    if p.blend:
        return max(required_warmup(sub) for sub in p.blend)
    req = max(p.vol_windows) + 1 if p.vol_target is not None else 2
    if p.signal_type == "wave_donchian":
        req = max(req, max(p.enter_window, p.exit_window) + 1)
        if p.gate_type in ("hl", "hl_and_sma"):
            req = max(req, p.hl_recent + p.hl_prior)
        if p.gate_type in ("sma_cross", "hl_and_sma"):
            req = max(req, p.gate_slow)
        if p.climax_mult is not None or p.super_climax_mult is not None:
            req = max(req, p.climax_ma)
            if p.climax_mult is not None and p.climax_rv_z is not None:
                req = max(req, p.climax_rv_window + 1)
        if (p.cycle_hi is not None or p.cycle_lo is not None) and p.cycle_ma > 0:
            req = max(req, p.cycle_ma)
    elif p.signal_type == "mac":
        req = max(req, p.slow_window)
    elif p.signal_type == "donchian":
        req = max(req, max(p.enter_window, p.exit_window) + 1)
    elif p.signal_type in ("comp", "vote"):
        req = max(req, max(p.horizons) + 1)
    elif p.signal_type == "sma":
        req = max(req, p.ma_window)
    elif p.signal_type == "sma_vote":
        req = max(req, max(p.ma_windows))
    elif p.signal_type == "comp_ma":
        req = max(req, max(max(p.horizons) + 1, p.ma_window))
    return req


def adaptive_climax_threshold(
    close: np.ndarray,
    climax_mult: float = 1.35,
    rv_window: int = 60,
    rv_z: float | None = 0.65,
    rv_floor: float = 0.25,
) -> np.ndarray:
    """Strictly causal V4–V7 Bounded Volatility-Adaptive Climax multiplier.

    Under 60d Brownian motion, std(Close / SMA60 - 1) ≈ RV60 * sqrt(60 / (3*252)) ≈ 0.282 * RV60.
    Setting `eff_mult = min(climax_mult, 1.0 + rv_z * max(RV60, rv_floor))` (rv_z=0.65 => ~2.3σ)
    detects calm-regime blow-offs (e.g. 2018-10-03 before Q4 oil crash) while capping at `climax_mult`
    (1.35x) during high-volatility war/crisis spikes. Setting `rv_z=None` recovers V3 fixed `climax_mult`.
    """
    n = len(close)
    if rv_z is None:
        return np.full(n, float(climax_mult), dtype=float)
    s = pd.Series(close, dtype=float)
    rv = (s.pct_change().rolling(rv_window).std(ddof=1) * np.sqrt(252.0)).to_numpy(dtype=float)
    eff = np.minimum(float(climax_mult), 1.0 + float(rv_z) * np.maximum(rv, float(rv_floor)))
    return eff


def higher_low_gate(close: np.ndarray, recent_w: int = 40, prior_w: int = 100) -> np.ndarray:
    """Strictly causal Higher-Low structural gate: min(recent_w) > min(preceding prior_w)."""
    s = pd.Series(close, dtype=float)
    r_lo = s.rolling(recent_w).min().to_numpy()
    p_lo = s.shift(recent_w).rolling(prior_w).min().to_numpy()
    return np.isfinite(r_lo) & np.isfinite(p_lo) & (r_lo > p_lo)


def sma_cross_gate(close: np.ndarray, fast_w: int = 20, slow_w: int = 100) -> np.ndarray:
    """Strictly causal macro trend gate: SMA(fast_w) > SMA(slow_w)."""
    s = pd.Series(close, dtype=float)
    fast = s.rolling(fast_w).mean().to_numpy()
    slow = s.rolling(slow_w).mean().to_numpy()
    return np.isfinite(fast) & np.isfinite(slow) & (fast > slow)


def donchian_state_series(close: np.ndarray, enter_window: int, exit_window: int) -> np.ndarray:
    """Strictly causal Turtle Donchian state in {0.0, 1.0}.

    At index `t`, compares `close[t]` against the prior `enter_window` closes `close[t-enter_window : t]`
    and the prior `exit_window` closes `close[t-exit_window : t]`. Uses ONLY `close[0..t]`.
    """
    n = len(close)
    state = np.zeros(n, dtype=float)
    start = max(enter_window, exit_window)
    in_pos = False
    for t in range(start, n):
        hi = float(np.max(close[t - enter_window : t]))
        lo = float(np.min(close[t - exit_window : t]))
        px = float(close[t])
        if not in_pos and px > hi:
            in_pos = True
        elif in_pos and px < lo:
            in_pos = False
        state[t] = 1.0 if in_pos else 0.0
    return state


def wave_donchian_state_series(
    close: np.ndarray,
    enter_window: int = 40,
    exit_window: int = 10,
    gate: np.ndarray | None = None,
    climax_ma: int = 60,
    climax_mult: float | None = 1.35,
    climax_rv_window: int = 60,
    climax_rv_z: float | None = 0.65,
    climax_rv_floor: float = 0.25,
    climax_exit: int = 5,
    climax_scale: float = 0.50,
    super_climax_mult: float | None = 1.60,
    super_climax_scale: float = 0.25,
    cycle_ma: int = 200,
    cycle_lo: float | None = 1.00,
    lo_scale: float = 0.70,
    cycle_hi: float | None = 1.75,
    hi_scale: float = 0.70,
) -> np.ndarray:
    """Strictly causal V7 Symmetric-Envelope 4-Phase Progressive-Harvest Wave-3/Wave-5 strength in [0.0, 1.0].

    - Entry requires `close[t] > max(close[t - enter_window : t])` AND `gate[t]` True (filters out
      Wave-1 dead-cat bounces and bear-market B-waves).
    - While in wave, exit triggers immediately on `close[t] < min(close[t - use_ext : t])`, where `use_ext`
      tightens from `exit_window` (10d) to `climax_exit` (5d) whenever Phase 3 or Phase 4 is active.
    - Strict-cap symmetric cycle envelope + 4-phase progressive blow-off harvest (never > 1.0):
        * Sub-Cycle Probe (V7, `Close < SMA200 * cycle_lo`): `lo_scale` (`0.70`) + `L10`
        * Phase 1 (Prime Wave-3 Main Impulse, `1.00..1.75 × SMA200`): `1.00` + `L10`
        * Phase 2 (Late Super-Cycle Altitude, `Close > SMA200 * cycle_hi`): `hi_scale` (`0.70`) + `L10`
        * Phase 3 (V4 Volatility-Adaptive Wave-5 Climax, `Close > SMA60 * eff_clx`): `climax_scale` (`0.50`) + `L5`
        * Phase 4 (V5 Super-Climax War-Spike Harvest, `Close > SMA60 * super_climax_mult`): `super_climax_scale` (`0.25`) + `L5`
      Setting `cycle_lo=None` recovers V6; additionally `gate_slow=60` recovers V5; `super_climax_mult=None` recovers V4.
    """
    n = len(close)
    state = np.zeros(n, dtype=float)
    s = pd.Series(close, dtype=float)
    need_clx_ma = (climax_mult is not None) or (super_climax_mult is not None)
    s_climax = s.rolling(climax_ma).mean().to_numpy() if need_clx_ma else None
    eff_clx = (
        adaptive_climax_threshold(close, climax_mult, climax_rv_window, climax_rv_z, climax_rv_floor)
        if climax_mult is not None
        else None
    )
    need_cyc_ma = (cycle_hi is not None or cycle_lo is not None) and cycle_ma > 0
    s_cycle = s.rolling(cycle_ma).mean().to_numpy() if need_cyc_ma else None
    start = max(enter_window, exit_window, climax_exit if need_clx_ma else 0)
    in_pos = False
    for t in range(start, n):
        hi = float(np.max(close[t - enter_window : t]))
        px = float(close[t])
        ok = True if gate is None else bool(gate[t])
        if not in_pos and px > hi and ok:
            in_pos = True
        if in_pos:
            clx_on = bool(
                climax_mult is not None
                and s_climax is not None
                and eff_clx is not None
                and np.isfinite(s_climax[t])
                and np.isfinite(eff_clx[t])
                and s_climax[t] > 0.0
                and px > s_climax[t] * eff_clx[t]
            )
            sup_on = bool(
                super_climax_mult is not None
                and s_climax is not None
                and np.isfinite(s_climax[t])
                and s_climax[t] > 0.0
                and px > s_climax[t] * super_climax_mult
            )
            cyc_lo_on = bool(
                cycle_lo is not None
                and s_cycle is not None
                and np.isfinite(s_cycle[t])
                and s_cycle[t] > 0.0
                and px < s_cycle[t] * cycle_lo
            )
            cyc_on = bool(
                cycle_hi is not None
                and s_cycle is not None
                and np.isfinite(s_cycle[t])
                and s_cycle[t] > 0.0
                and px > s_cycle[t] * cycle_hi
            )
            use_ext = climax_exit if (clx_on or sup_on) else exit_window
            lo = float(np.min(close[t - use_ext : t]))
            if px < lo:
                in_pos = False
                state[t] = 0.0
                continue
            sc = 1.0
            if cyc_lo_on:
                sc = min(sc, lo_scale)
            if cyc_on:
                sc = min(sc, hi_scale)
            if clx_on:
                sc = min(sc, climax_scale)
            if sup_on:
                sc = min(sc, super_climax_scale)
            state[t] = sc
    return state


def compute_signal_series(close: np.ndarray, p: Params) -> np.ndarray:
    """Vectorized strictly causal target weight series `w[i]` computed using ONLY `close[0..i]`."""
    if p.blend:
        return np.mean([compute_signal_series(close, sub) for sub in p.blend], axis=0)

    n = len(close)
    s = pd.Series(close, dtype=float)

    if p.signal_type == "wave_donchian":
        if p.gate_type == "none":
            gate = None
        elif p.gate_type == "hl":
            gate = higher_low_gate(close, p.hl_recent, p.hl_prior)
        elif p.gate_type == "sma_cross":
            gate = sma_cross_gate(close, p.gate_fast, p.gate_slow)
        elif p.gate_type == "hl_and_sma":
            gate = higher_low_gate(close, p.hl_recent, p.hl_prior) & sma_cross_gate(close, p.gate_fast, p.gate_slow)
        else:
            raise ValueError(f"Unknown gate_type: {p.gate_type}")
        strength = wave_donchian_state_series(
            close,
            enter_window=p.enter_window,
            exit_window=p.exit_window,
            gate=gate,
            climax_ma=p.climax_ma,
            climax_mult=p.climax_mult,
            climax_rv_window=p.climax_rv_window,
            climax_rv_z=p.climax_rv_z,
            climax_rv_floor=p.climax_rv_floor,
            climax_exit=p.climax_exit,
            climax_scale=p.climax_scale,
            super_climax_mult=p.super_climax_mult,
            super_climax_scale=p.super_climax_scale,
            cycle_ma=p.cycle_ma,
            cycle_lo=p.cycle_lo,
            lo_scale=p.lo_scale,
            cycle_hi=p.cycle_hi,
            hi_scale=p.hi_scale,
        )
    elif p.signal_type == "mac":
        fast = s.rolling(p.fast_window).mean().to_numpy()
        slow = s.rolling(p.slow_window).mean().to_numpy()
        strength = np.where(np.isfinite(fast) & np.isfinite(slow) & (fast > slow), 1.0, 0.0)
    elif p.signal_type == "donchian":
        strength = donchian_state_series(close, p.enter_window, p.exit_window)
    elif p.signal_type == "comp":
        moms = [(s / s.shift(h) - 1.0).to_numpy() for h in p.horizons]
        mom = np.mean(moms, axis=0)
        strength = np.where(np.isfinite(mom) & (mom > 0.0), 1.0, 0.0)
    elif p.signal_type == "vote":
        votes = [np.where(np.isfinite(x) & (x > 0.0), 1.0, 0.0) for x in ((s / s.shift(h) - 1.0).to_numpy() for h in p.horizons)]
        strength = np.mean(votes, axis=0)
    elif p.signal_type == "sma":
        ma = s.rolling(p.ma_window).mean().to_numpy()
        strength = np.where(np.isfinite(ma) & (close > ma), 1.0, 0.0)
    elif p.signal_type == "sma_vote":
        votes = [np.where(np.isfinite(m_) & (close > m_), 1.0, 0.0) for m_ in (s.rolling(w).mean().to_numpy() for w in p.ma_windows)]
        strength = np.mean(votes, axis=0)
    elif p.signal_type == "comp_ma":
        mom = np.mean([(s / s.shift(h) - 1.0).to_numpy() for h in p.horizons], axis=0)
        ma = s.rolling(p.ma_window).mean().to_numpy()
        strength = np.where(np.isfinite(mom) & np.isfinite(ma) & (mom > 0.0) & (close > ma), 1.0, 0.0)
    else:
        raise ValueError(f"Unknown signal_type: {p.signal_type}")

    if p.vol_target is None:
        cap = np.full(n, p.max_weight, dtype=float)
    else:
        rets = s.pct_change()
        rvs = [(rets.rolling(w).std(ddof=1) * np.sqrt(252.0)).to_numpy() for w in p.vol_windows]
        rv = np.nan_to_num(np.maximum.reduce(rvs), nan=1.0)
        cap = np.minimum(p.max_weight, p.vol_target / np.maximum(rv, p.vol_floor))

    return np.clip(strength * cap, 0.0, p.max_weight)


def slice_target_weight(close: np.ndarray, i: int, p: Params) -> float:
    """Single-point wrapper returning causal target weight at index `i` using ONLY `close[:i+1]`."""
    return float(compute_signal_series(close[: i + 1], p)[-1])


def build_schedule(days: pd.DatetimeIndex, p: Params) -> tuple[dict[int, int], int]:
    """Return ({day_index: slice_id}, num_slices) over `days`."""
    n = len(days)
    if p.rebalance_mode == "daily":
        return {i: 0 for i in range(n)}, 1

    if p.rebalance_mode in ("dual_slice", "monthly"):
        tranche_days = p.tranche_days if p.rebalance_mode == "dual_slice" else (p.tranche_days[0],)
        day_to_slice = {d: idx for idx, d in enumerate(tranche_days)}
        sched: dict[int, int] = {}
        ym = days.year * 12 + days.month
        k = 0
        for i in range(n):
            k = k + 1 if i and ym[i] == ym[i - 1] else 1
            if k in day_to_slice:
                sched[i] = day_to_slice[k]
        return sched, len(tranche_days)

    if p.rebalance_mode in ("weekly_full", "weekly_gtc", "weekly_risk_gtc", "weekly_2slice", "weekly_4slice"):
        n_slices = {"weekly_full": 1, "weekly_gtc": 1, "weekly_risk_gtc": 1, "weekly_2slice": 2, "weekly_4slice": 4}[p.rebalance_mode]
        iso = days.isocalendar()
        wk_id = (iso["year"].to_numpy() * 100 + iso["week"].to_numpy()).astype(int)
        sched = {}
        week_count = 0
        i = 0
        while i < n:
            j = i
            while j < n and wk_id[j] == wk_id[i]:
                j += 1
            pick = min(i + p.week_offset, j - 1)
            sched[pick] = week_count % n_slices
            week_count += 1
            i = j
        return sched, n_slices

    raise ValueError(f"Unknown rebalance_mode: {p.rebalance_mode}")


def plan_single_asset(
    target_w: float,
    pos: float,
    px: float,
    cash: float,
    tax_of: Callable[[float], float],
    band: float,
    cost: float = 0.0,
    lot: int = 0,
    is_init: bool = False,
) -> tuple[float, float]:
    """Compute (sell_units, buy_units) for a single-asset (2038 + cash) account.

    Matches docs/logic.js `planOrders` exactly (up to lot/tick rounding).
    """
    val = pos * px
    eq = cash + val
    if eq <= 0:
        return 0.0, 0.0
    cur_w = val / eq
    diff = target_w - cur_w

    sell = 0.0
    want_buy = False

    if is_init:
        if target_w > 1e-6:
            want_buy = True
    elif target_w <= 1e-9 and pos > 0:
        sell = pos
    elif pos <= 1e-12 and target_w > 1e-6:
        want_buy = True
    elif abs(diff) >= band:
        if diff < 0:
            raw_sell = (val - target_w * eq) / px
            if lot > 0:
                sell = min(pos, float(int(raw_sell // lot) * lot))
            else:
                sell = min(pos, max(0.0, raw_sell))
        else:
            want_buy = True

    if sell > 0:
        sell_proceeds = sell * px * (1.0 - cost)
        cash_after = cash + sell_proceeds - tax_of(sell)
    else:
        cash_after = cash

    rem_val = (pos - sell) * px
    eq_after = cash_after + rem_val

    buy = 0.0
    if want_buy and cash_after > 0:
        want_yen = max(0.0, target_w * eq_after - rem_val)
        max_spend = min(want_yen, cash_after / (1.0 + cost))
        if lot > 0:
            unit_cost = px * (1.0 + cost) * lot
            buy = float(int(max_spend // unit_cost) * lot)
        else:
            buy = max_spend / px

    return sell, buy


@dataclass
class Result:
    equity: pd.Series             # daily after-withholding-tax NAV (JPY)
    final_after_tax: float        # terminal value after selling all holdings & settling tax
    orders: int                   # number of executed buy/sell orders
    turnover: float               # cumulative one-way turnover (fraction of equity)
    targets: pd.Series            # target weight decided on each rebalance/signal day
    weights: pd.Series            # daily actual 2038 weight (after day's trades)
    holdings: pd.DataFrame        # columns ["2038", "cash"] in JPY
    tax_paid: float               # total cumulative tax paid (including terminal settlement)
    cost_paid: float              # total cumulative transaction cost paid

    def years(self) -> float:
        return max((self.equity.index[-1] - self.equity.index[0]).days / 365.25, 1e-6)

    def cagr(self) -> float:
        return (self.final_after_tax / float(self.equity.iloc[0])) ** (1.0 / self.years()) - 1.0

    def maxdd(self) -> float:
        return float((self.equity / self.equity.cummax() - 1.0).min())

    def vol(self) -> float:
        r = self.equity.pct_change().dropna()
        return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r) > 1 else 0.0

    def sharpe(self) -> float:
        r = self.equity.pct_change().dropna()
        sd = float(r.std(ddof=1)) if len(r) > 1 else 0.0
        return float(r.mean() / sd * np.sqrt(TRADING_DAYS_PER_YEAR)) if sd > 1e-12 else 0.0

    def calmar(self) -> float:
        dd = abs(self.maxdd())
        return self.cagr() / dd if dd > 1e-9 else 0.0

    def exposure(self) -> float:
        return float(self.weights.mean())

    def trades_per_year(self) -> float:
        return self.orders / self.years()

    def time_in_market(self, thresh: float = 0.01) -> float:
        return float((self.weights > thresh).mean())

    def wave_ledger(self, thresh: float = 0.01) -> list[dict]:
        """Return trade-by-trade wave ledger with PnL, holding days, MFE, MAE, and peak exposure."""
        in_mkt = self.weights > thresh
        waves: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
        cur_s: pd.Timestamp | None = None
        for i, (dt, val) in enumerate(in_mkt.items()):
            if val and cur_s is None:
                cur_s = dt
            elif not val and cur_s is not None:
                waves.append((cur_s, in_mkt.index[i - 1], dt))
                cur_s = None
        if cur_s is not None:
            waves.append((cur_s, in_mkt.index[-1], in_mkt.index[-1]))

        ledger: list[dict] = []
        for idx_w, (s_dt, e_dt, ex_dt) in enumerate(waves, start=1):
            idx_s = int(self.equity.index.get_loc(s_dt))
            idx_ex = int(self.equity.index.get_loc(ex_dt))
            eq_b = float(self.equity.iloc[idx_s - 1]) if idx_s > 0 else float(self.equity.iloc[0])
            sub_eq = self.equity.iloc[idx_s : idx_ex + 1]
            pnl = float(sub_eq.iloc[-1]) / eq_b - 1.0
            mfe = float(sub_eq.max()) / eq_b - 1.0
            mae = float(sub_eq.min()) / eq_b - 1.0
            sub_w = self.weights.iloc[idx_s : idx_ex + 1]
            ledger.append({
                "wave_id": idx_w,
                "entry": str(s_dt.date()),
                "exit": str(ex_dt.date()),
                "hold_days": int(self.equity.index.get_loc(e_dt) - idx_s + 1),
                "pnl_pct": round(pnl * 100.0, 2),
                "mfe_pct": round(mfe * 100.0, 2),
                "mae_pct": round(mae * 100.0, 2),
                "peak_w_pct": round(float(sub_w.max()) * 100.0, 1),
                "avg_w_pct": round(float(sub_w.mean()) * 100.0, 1),
            })
        return ledger

    def wave_summary(self, thresh: float = 0.01) -> dict:
        ledger = self.wave_ledger(thresh=thresh)
        pnls = [w["pnl_pct"] / 100.0 for w in ledger]
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x <= 0]
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        return {
            "count": len(ledger),
            "wins": len(wins),
            "win_rate": (len(wins) / len(ledger)) if ledger else 0.0,
            "worst_wave": min(pnls) if pnls else 0.0,
            "best_wave": max(pnls) if pnls else 0.0,
            "avg_win": (float(np.mean(wins)) if wins else 0.0),
            "avg_loss": (float(np.mean(losses)) if losses else 0.0),
            "profit_factor": (gross_win / gross_loss) if gross_loss > 1e-12 else 0.0,
            "median_mfe": (float(np.median([w["mfe_pct"] for w in ledger])) / 100.0 if ledger else 0.0),
            "median_mae": (float(np.median([w["mae_pct"] for w in ledger])) / 100.0 if ledger else 0.0),
        }

    def risk_scorecard(self) -> dict[str, float | int]:
        """Return institutional tail-risk scorecard (Sortino, CVaR 95/99, Ulcer, Martin, Omega, Max Recovery)."""
        rets = self.equity.pct_change().dropna().to_numpy(dtype=float)
        dd = (self.equity / self.equity.cummax() - 1.0).to_numpy(dtype=float)
        ann_ret = self.cagr()
        downside = np.minimum(rets, 0.0)
        down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(rets) else 0.0
        sortino = float(rets.mean() * TRADING_DAYS_PER_YEAR / max(down_dev, 1e-12)) if len(rets) else 0.0
        q05 = float(np.quantile(rets, 0.05)) if len(rets) else 0.0
        q01 = float(np.quantile(rets, 0.01)) if len(rets) else 0.0
        q95 = float(np.quantile(rets, 0.95)) if len(rets) else 0.0
        cvar95 = float(rets[rets <= q05].mean()) if len(rets) else 0.0
        cvar99 = float(rets[rets <= q01].mean()) if len(rets) else 0.0
        ulcer = float(np.sqrt(np.mean((dd * 100.0) ** 2))) if len(dd) else 0.0
        martin = float((ann_ret * 100.0) / max(ulcer, 1e-12))
        pos_sum = float(rets[rets > 0.0].sum()) if len(rets) else 0.0
        neg_sum = float(abs(rets[rets < 0.0].sum())) if len(rets) else 0.0
        omega = pos_sum / max(neg_sum, 1e-12)
        max_rec, cur_rec = 0, 0
        for u in dd < -1e-12:
            if u:
                cur_rec += 1
                if cur_rec > max_rec:
                    max_rec = cur_rec
            else:
                cur_rec = 0
        tail_ratio = q95 / max(abs(q05), 1e-12)
        return {
            "sortino": sortino,
            "cvar95": cvar95,
            "cvar99": cvar99,
            "ulcer_index": ulcer,
            "martin_ratio": martin,
            "omega_ratio": omega,
            "max_recovery_days": max_rec,
            "tail_ratio": tail_ratio,
        }


def run(
    m: Market,
    p: Params,
    start: str,
    end: str | None = None,
    capital: float = 1_000_000.0,
) -> Result:
    """Run strictly causal single-asset 2038 backtest in Japanese 特定口座."""
    i0 = int(m.days.searchsorted(pd.Timestamp(start)))
    i1 = int(m.days.searchsorted(pd.Timestamp(end), side="right")) if end else len(m.days)
    need = required_warmup(p)
    if i0 <= need:
        raise ValueError(f"start={start} (idx={i0}) does not leave enough warmup ({need} days)")

    sig_vec = compute_signal_series(m.close, p)
    sched, n_slices = build_schedule(m.days, p)

    # Initialize every slice to its latest signal strictly <= i0 - 1
    slice_w = np.zeros(n_slices, dtype=float)
    for s in range(n_slices):
        prev_idx = next((idx for idx in range(i0, need, -1) if sched.get(idx) == s), None)
        slice_w[s] = sig_vec[prev_idx - 1] if prev_idx is not None else sig_vec[i0 - 1]
        if p.rebalance_mode == "weekly_gtc" and prev_idx is not None and slice_w[s] > 1e-9:
            if np.any(sig_vec[prev_idx:i0] <= 1e-9):
                slice_w[s] = 0.0
        elif p.rebalance_mode == "weekly_risk_gtc" and prev_idx is not None and prev_idx < i0 and slice_w[s] > 1e-9:
            slice_w[s] = min(slice_w[s], float(np.min(sig_vec[prev_idx:i0])))

    pos, avg_cost, cash = 0.0, 0.0, float(capital)
    year, ytd, paid = m.days[i0].year, 0.0, 0.0
    carry_pool: list[list[float]] = []

    n_out = i1 - i0
    eq = np.empty(n_out, dtype=float)
    actual_w = np.empty(n_out, dtype=float)
    held_2038 = np.empty(n_out, dtype=float)
    held_cash = np.empty(n_out, dtype=float)

    orders = 0
    turnover = 0.0
    total_tax = 0.0
    total_cost = 0.0
    # Delay queue stores (exec_day_idx, snapshot_target_weight, is_init_flag)
    queue: deque[tuple[int, float, bool]] = deque()
    target_hist: list[tuple[pd.Timestamp, float]] = []

    for i in range(i0, i1):
        if m.days[i].year != year:
            if p.carry:
                if ytd < 0.0:
                    carry_pool.append([year, -ytd])
                else:
                    for q in carry_pool:
                        if year - q[0] <= 3 and ytd > 0.0:
                            used = min(ytd, q[1])
                            q[1] -= used
                            ytd -= used
                            refund = used * p.tax
                            cash += refund
                            total_tax -= refund
            year, ytd, paid = m.days[i].year, 0.0, 0.0

        # Refresh slice strictly using <= i - 1
        if i in sched:
            slice_w[sched[i]] = sig_vec[i - 1]
            tw_snap = float(np.mean(slice_w))
            target_hist.append((m.days[i], tw_snap))
            queue.append((i + p.delay, tw_snap, i == i0))
        elif p.rebalance_mode == "weekly_gtc" and slice_w[0] > 1e-9 and sig_vec[i - 1] <= 1e-9:
            # V5 Daily GTC hard stop (逆指値 L10/L5): exit immediately without waiting for next Monday
            slice_w[0] = 0.0
            target_hist.append((m.days[i], 0.0))
            queue.append((i + p.delay, 0.0, False))
        elif p.rebalance_mode == "weekly_risk_gtc" and slice_w[0] > 1e-9 and sig_vec[i - 1] < slice_w[0] - 1e-6:
            # V7 Daily Risk-Off Guard: any phase lock-profit trim or L10/L5 stop executes immediately next morning
            tw_snap = float(sig_vec[i - 1])
            slice_w[0] = tw_snap
            target_hist.append((m.days[i], tw_snap))
            queue.append((i + p.delay, tw_snap, False))
        elif i == i0:
            tw_snap = float(np.mean(slice_w))
            target_hist.append((m.days[i], tw_snap))
            queue.append((i, tw_snap, True))

        # Execute any orders scheduled for day `i` (take the latest target due on day `i`)
        due_tw: float | None = None
        due_init = False
        while queue and queue[0][0] <= i:
            _, due_tw, flag = queue.popleft()
            due_init = due_init or flag

        if due_tw is not None:
            px = float(m.exec_px[i])
            sell_net_px = px * (1.0 - p.cost)

            def tax_of(sell_u: float) -> float:
                return p.tax * max(0.0, ytd + sell_u * (sell_net_px - avg_cost)) - paid

            sell_u, buy_u = plan_single_asset(
                target_w=due_tw,
                pos=pos,
                px=px,
                cash=cash,
                tax_of=tax_of,
                band=p.band,
                cost=p.cost,
                lot=p.lot,
                is_init=due_init,
            )
            eq_before = cash + pos * px

            if sell_u > 0.0:
                t_amt = tax_of(sell_u)
                realized = sell_u * (sell_net_px - avg_cost)
                ytd += realized
                paid += t_amt
                total_tax += t_amt
                total_cost += sell_u * px * p.cost
                cash += sell_u * sell_net_px - t_amt
                pos = max(0.0, pos - sell_u)
                if pos * px < 1e-6:
                    pos = 0.0
                    avg_cost = 0.0
                orders += 1
                turnover += (sell_u * px) / max(eq_before, 1e-9)

            if buy_u > 0.0:
                spend = buy_u * px * (1.0 + p.cost)
                if spend > cash:
                    if p.lot > 0:
                        buy_u = float(int(cash // (px * (1.0 + p.cost) * p.lot)) * p.lot)
                    else:
                        buy_u = cash / (px * (1.0 + p.cost))
                    spend = buy_u * px * (1.0 + p.cost)
                if buy_u > 0.0:
                    new_pos = pos + buy_u
                    avg_cost = (pos * avg_cost + spend) / new_pos
                    pos = new_pos
                    cash -= spend
                    total_cost += buy_u * px * p.cost
                    orders += 1
                    turnover += (buy_u * px) / max(eq_before, 1e-9)

        vpx = float(m.val_px[i])
        val_2038 = pos * vpx
        cur_eq = cash + val_2038
        eq[i - i0] = cur_eq
        actual_w[i - i0] = val_2038 / cur_eq if cur_eq > 0 else 0.0
        held_2038[i - i0] = val_2038
        held_cash[i - i0] = cash

    last_px = float(m.val_px[i1 - 1])
    if pos > 0.0:
        sell_net_px = last_px * (1.0 - p.cost)
        gain = pos * (sell_net_px - avg_cost)
        term_tax = p.tax * max(0.0, ytd + gain) - paid
        total_tax += term_tax
        total_cost += pos * last_px * p.cost
        final_after_tax = cash + pos * sell_net_px - term_tax
    else:
        final_after_tax = cash

    idx = m.days[i0:i1]
    return Result(
        equity=pd.Series(eq, index=idx),
        final_after_tax=float(final_after_tax),
        orders=orders,
        turnover=float(turnover),
        targets=pd.Series([w for _, w in target_hist], index=[d for d, _ in target_hist], name="target_2038"),
        weights=pd.Series(actual_w, index=idx, name="weight_2038"),
        holdings=pd.DataFrame({"2038": held_2038, "cash": held_cash}, index=idx),
        tax_paid=float(total_tax),
        cost_paid=float(total_cost),
    )


def buy_hold(
    m: Market,
    start: str,
    end: str | None = None,
    weight: float = 1.0,
    capital: float = 1_000_000.0,
    cost: float = 0.0010,
    tax: float = TAX_RATE,
) -> Result:
    """Buy-and-hold benchmark at fixed initial weight (default 100% 2038)."""
    i0 = int(m.days.searchsorted(pd.Timestamp(start)))
    i1 = int(m.days.searchsorted(pd.Timestamp(end), side="right")) if end else len(m.days)
    px0 = float(m.exec_px[i0])
    invest = capital * weight
    units = invest / (px0 * (1.0 + cost))
    cash = capital - invest
    val_2038 = units * m.val_px[i0:i1]
    eq = cash + val_2038
    last_px = float(m.val_px[i1 - 1])
    proceeds = units * last_px * (1.0 - cost)
    gain = proceeds - invest
    term_tax = tax * max(0.0, gain)
    final = cash + proceeds - term_tax
    idx = m.days[i0:i1]
    return Result(
        equity=pd.Series(eq, index=idx),
        final_after_tax=float(final),
        orders=1,
        turnover=weight,
        targets=pd.Series([weight], index=[idx[0]]),
        weights=pd.Series(val_2038 / eq, index=idx),
        holdings=pd.DataFrame({"2038": val_2038, "cash": np.full(len(idx), cash)}, index=idx),
        tax_paid=float(term_tax),
        cost_paid=float(units * px0 * cost + units * last_px * cost),
    )
