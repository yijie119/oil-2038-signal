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
    #   - "mac"      : SMA(fast_window) > SMA(slow_window) -> 1 else 0
    #   - "donchian" : Stateful Turtle channel breakout (enter on > high(enter_window), exit on < low(exit_window))
    #   - "comp"     : mean(R_h for h in horizons) > 0 -> 1 else 0
    #   - "vote"     : mean(R_h > 0 for h in horizons) in [0, 1]
    #   - "sma"      : Close > SMA(ma_window) -> 1 else 0
    #   - "sma_vote" : mean(Close > SMA(w) for w in ma_windows) in [0, 1]
    #   - "comp_ma"  : (mean(R_h) > 0) and (Close > SMA(ma_window)) -> 1 else 0
    signal_type: str = "mac"
    fast_window: int = 10
    slow_window: int = 30
    enter_window: int = 20
    exit_window: int = 10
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
    """Canonical strategy presets used across research, live signal updater, A4 flowcharts, and PWA."""
    mac_10_30 = Params(signal_type="mac", fast_window=10, slow_window=30, max_weight=1.0)
    don_20_10 = Params(signal_type="donchian", enter_window=20, exit_window=10, max_weight=1.0)

    if key == "OIL_STD":
        # Balanced primary preset: 50% MAC(10/30) + 50% Donchian(20/10), max 50% cap (0% / 25% / 50%)
        return Params(
            blend=(replace(mac_10_30, max_weight=0.50), replace(don_20_10, max_weight=0.50)),
            max_weight=0.50,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "OIL_AGG":
        # Aggressive preset: same dual CTA engine, max 70% cap (0% / 35% / 70%)
        return Params(
            blend=(replace(mac_10_30, max_weight=0.70), replace(don_20_10, max_weight=0.70)),
            max_weight=0.70,
            rebalance_mode="daily",
            band=0.08,
        )
    if key == "OIL_WEEKLY":
        # Low-maintenance weekly preset: Monday-only evaluation of the same dual CTA engine, max 50% cap
        return Params(
            blend=(replace(mac_10_30, max_weight=0.50), replace(don_20_10, max_weight=0.50)),
            max_weight=0.50,
            rebalance_mode="weekly_full",
            week_offset=0,
            band=0.08,
        )
    if key == "OIL_DUAL":
        # Dual-slice (Day 1 & Day 11) preset: matches scheme-a-signal / CN- calendar cadence, max 50% cap
        return Params(
            blend=(replace(mac_10_30, max_weight=0.50), replace(don_20_10, max_weight=0.50)),
            max_weight=0.50,
            rebalance_mode="dual_slice",
            tranche_days=(1, 11),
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
    if p.signal_type == "mac":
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


def compute_signal_series(close: np.ndarray, p: Params) -> np.ndarray:
    """Vectorized strictly causal target weight series `w[i]` computed using ONLY `close[0..i]`."""
    if p.blend:
        return np.mean([compute_signal_series(close, sub) for sub in p.blend], axis=0)

    n = len(close)
    s = pd.Series(close, dtype=float)

    if p.signal_type == "mac":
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

    if p.rebalance_mode in ("weekly_full", "weekly_2slice", "weekly_4slice"):
        n_slices = {"weekly_full": 1, "weekly_2slice": 2, "weekly_4slice": 4}[p.rebalance_mode]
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
